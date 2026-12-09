"""Hybrid Okapi BM25 + TF-IDF/LSA semantic retrieval, RRF fusion, reranking, and ACL-isolated cache."""

import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .security import RAGError, now_utc, parse_utc, sha256_hex

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def bm25_scores(
    query_tokens: list[str], doc_tokens: list[list[str]], *, k1: float = 1.5, b: float = 0.75
) -> np.ndarray:
    """Compute Okapi BM25 scores across tokenized chunks."""
    n_docs = len(doc_tokens)
    if n_docs == 0 or not query_tokens:
        return np.zeros(n_docs, dtype=float)
    lengths = np.array([len(toks) for toks in doc_tokens], dtype=float)
    avgdl = max(float(np.mean(lengths)), 1.0)
    tfs = [Counter(toks) for toks in doc_tokens]

    scores = np.zeros(n_docs, dtype=float)
    for term in set(query_tokens):
        df = sum(1 for tf in tfs if term in tf)
        if df == 0:
            continue
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(term, 0)
            if f > 0:
                denom = f + k1 * (1.0 - b + b * (lengths[i] / avgdl))
                scores[i] += idf * ((f * (k1 + 1.0)) / denom)
    return scores


def semantic_cosine_scores(query: str, texts: list[str]) -> np.ndarray:
    """Compute TF-IDF + LSA (TruncatedSVD) dense cosine similarity when corpus >= 3 chunks."""
    if not texts:
        return np.zeros(0, dtype=float)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    analyzer = vec.build_analyzer()
    if not any(analyzer(text) for text in texts):
        return np.zeros(len(texts), dtype=float)
    doc_mat = vec.fit_transform(texts)
    q_mat = vec.transform([query])
    tfidf_sim = np.asarray(cosine_similarity(q_mat, doc_mat)).ravel()
    if doc_mat.shape[0] >= 4 and doc_mat.shape[1] >= 4:
        n_comp = min(32, doc_mat.shape[0] - 1, doc_mat.shape[1] - 1)
        if n_comp >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            doc_dense = svd.fit_transform(doc_mat)
            q_dense = svd.transform(q_mat)
            lsa_sim = np.asarray(cosine_similarity(q_dense, doc_dense)).ravel()
            return 0.65 * tfidf_sim + 0.35 * np.maximum(lsa_sim, 0.0)
    return tfidf_sim


def retrieval_snapshot(db_wrapper, *, allowed_collections, collection_filter=None, as_of=None):
    """Read only currently authorized source content eligible by publication AND capture.

    Current deletion/collection restrictions take precedence over historical replay.
    Metadata and chunks come from one SQLite read snapshot, before any model fit/cache.
    """
    if (
        not isinstance(allowed_collections, list)
        or len(allowed_collections) > 1000
        or any(
            not isinstance(c, str) or (c != "*" and not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", c))
            for c in allowed_collections
        )
    ):
        raise RAGError("Explicit valid collection permissions required")
    if collection_filter is not None and not re.fullmatch(
        r"[a-z][a-z0-9_-]{0,63}", collection_filter
    ):
        raise RAGError("Invalid collection filter")
    cutoff = parse_utc(as_of or now_utc())
    permitted = []
    total_bytes = 0
    with db_wrapper.transaction() as db:
        row = db.execute("SELECT value FROM meta_state WHERE key='index_version'").fetchone()
        index_version = int(row[0]) if row else 1
        if not allowed_collections:
            return index_version, [], sha256_hex([])
        conditions = ["active=1"]
        args = []
        if "*" not in allowed_collections:
            conditions.append("collection IN (" + ",".join("?" for _ in allowed_collections) + ")")
            args.extend(allowed_collections)
        if collection_filter is not None:
            conditions.append("collection=?")
            args.append(collection_filter)
        sql = (
            "SELECT doc_id,collection FROM documents WHERE "  # noqa: S608 -- fixed SQL clauses, bound source values
            + " AND ".join(conditions)
            + " ORDER BY doc_id LIMIT 2001"
        )  # noqa: S608 -- only fixed clauses/placeholders; all source values are bound
        current = db.execute(sql, args).fetchall()
        if len(current) > 2000:
            raise RAGError("Authorized retrieval document budget exceeded")
        for header in current:
            versions = db.execute(
                "SELECT version,collection,published_at,created_at FROM documents WHERE doc_id=? ORDER BY version DESC LIMIT 1001",
                (header["doc_id"],),
            ).fetchall()
            if len(versions) > 1000:
                raise RAGError("Authorized version-history budget exceeded")
            chosen = None
            for version in versions:
                try:
                    available = max(
                        parse_utc(version["published_at"]), parse_utc(version["created_at"])
                    )
                except RAGError:
                    continue  # Legacy invalid availability is never treated as eligible evidence.
                if available <= cutoff:
                    chosen = version
                    break
            if chosen is None:
                continue
            if (
                "*" not in allowed_collections and chosen["collection"] not in allowed_collections
            ) or (collection_filter is not None and chosen["collection"] != collection_filter):
                continue
            rows = db.execute(
                "SELECT * FROM chunks WHERE doc_id=? AND version=? ORDER BY chunk_idx",
                (header["doc_id"], chosen["version"]),
            ).fetchall()
            for record in rows:
                body = record["text"].encode("utf-8")
                total_bytes += len(body)
                if len(permitted) >= 2000 or total_bytes > 8_000_000:
                    raise RAGError("Authorized retrieval text budget exceeded")
                if record["chunk_sha256"] != sha256_hex(body):
                    raise RAGError("Evidence chunk integrity failed")
                if (
                    record["collection"] != chosen["collection"]
                    or record["published_at"] != chosen["published_at"]
                ):
                    raise RAGError("Evidence source metadata integrity failed")
                permitted.append({**dict(record), "ingested_at": chosen["created_at"]})
    fingerprint = sha256_hex(
        [
            {
                k: row[k]
                for k in ["chunk_id", "chunk_sha256", "collection", "published_at", "ingested_at"]
            }
            for row in permitted
        ]
    )
    return index_version, permitted, fingerprint


def retrieve_hybrid(
    db_wrapper, query, *, allowed_collections, top_k=5, collection_filter=None, as_of=None
):
    version, rows, _ = retrieval_snapshot(
        db_wrapper,
        allowed_collections=allowed_collections,
        collection_filter=collection_filter,
        as_of=as_of,
    )
    return version, rank_snapshot(query, rows, top_k=top_k)


def rank_snapshot(query, permitted, *, top_k=5):
    """Rank a previously admitted snapshot; no source acquisition or permission grant."""
    if not permitted:
        return []
    texts = [r["text"] for r in permitted]
    q_toks = tokenize(query)
    doc_toks = [tokenize(t) for t in texts]
    bm25 = bm25_scores(q_toks, doc_toks)
    sem = semantic_cosine_scores(query, texts)

    # Reciprocal Rank Fusion (RRF) + exact query-token coverage reranker
    bm25_ranks = np.argsort(np.argsort(-bm25))
    sem_ranks = np.argsort(np.argsort(-sem))
    q_set = set(q_toks)

    scored = []
    for i, item in enumerate(permitted):
        rrf = (1.0 / (60.0 + bm25_ranks[i])) + (1.0 / (60.0 + sem_ranks[i]))
        d_set = set(doc_toks[i])
        coverage = len(q_set & d_set) / max(1, len(q_set))
        # Combined relevance score combining semantic cosine, normalized BM25, RRF, and coverage
        bm25_norm = float(bm25[i] / (1.0 + bm25[i])) if bm25[i] > 0 else 0.0
        sem_val = float(max(0.0, sem[i]))
        final_score = 0.40 * sem_val + 0.35 * bm25_norm + 0.25 * coverage + 0.5 * rrf
        # Require at least one lexical or semantic match
        if bm25[i] <= 0.0 and sem_val <= 0.05:
            continue
        scored.append(
            {
                **item,
                "bm25_score": float(bm25[i]),
                "semantic_score": sem_val,
                "coverage": float(coverage),
                "score": float(final_score),
            }
        )

    scored.sort(key=lambda x: (-x["score"], x["chunk_id"]))
    return scored[:top_k]
