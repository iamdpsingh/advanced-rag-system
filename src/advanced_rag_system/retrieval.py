"""Hybrid Okapi BM25 + TF-IDF/LSA semantic retrieval, RRF fusion, reranking, and ACL-isolated cache."""

import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .security import RAGDatabase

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


def retrieve_hybrid(
    db_wrapper: RAGDatabase,
    query: str,
    *,
    allowed_collections: list[str],
    top_k: int = 5,
    collection_filter: str | None = None,
) -> tuple[int, list[dict]]:
    """Retrieve and rerank ACL-permitted active chunks via BM25 + semantic RRF."""
    with db_wrapper.transaction() as db:
        ver_row = db.execute("SELECT value FROM meta_state WHERE key='index_version'").fetchone()
        index_version = int(ver_row[0]) if ver_row else 1
        rows = db.execute("SELECT * FROM chunks WHERE active=1 ORDER BY chunk_id").fetchall()

    allow_all = "*" in allowed_collections
    permitted = []
    for r in rows:
        col = r["collection"]
        if not allow_all and col not in allowed_collections:
            continue
        if collection_filter is not None and col != collection_filter:
            continue
        permitted.append(dict(r))

    if not permitted:
        return index_version, []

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
    return index_version, scored[:top_k]
