"""Grounded answer synthesis, numeric/claim conflict detection, freshness, and abstention."""

import json
import re

from .ingestion import delete_document, ingest_document
from .retrieval import retrieve_hybrid
from .security import (
    RAGDatabase,
    RAGError,
    canonical_json,
    detect_prompt_injection,
    now_utc,
    sha256_hex,
)

NUM_RE = re.compile(r"(?<![\w.])[+-]?(?:[0-9]+(?:\.[0-9]+)?)(?:%|x|B|M|K)?(?![\w.])")


def detect_conflicts(hits: list[dict]) -> list[dict]:
    """Detect conflicting numeric figures across distinct retrieved documents."""
    if len(hits) < 2:
        return []
    by_doc: dict[str, set[str]] = {}
    for h in hits:
        nums = set(NUM_RE.findall(h["text"]))
        if nums:
            by_doc.setdefault(h["doc_id"], set()).update(nums)
    if len(by_doc) < 2:
        return []
    doc_ids = sorted(by_doc)
    conflicts = []
    for i in range(len(doc_ids)):
        for j in range(i + 1, len(doc_ids)):
            d1, d2 = doc_ids[i], doc_ids[j]
            s1, s2 = by_doc[d1], by_doc[d2]
            if s1 != s2 and not (s1 <= s2 or s2 <= s1):
                conflicts.append(
                    {
                        "doc_a": d1,
                        "values_a": sorted(s1),
                        "doc_b": d2,
                        "values_b": sorted(s2),
                    }
                )
    return conflicts


class RAGPipeline:
    """High-level SDK & service pipeline enforcing ACLs, caching, grounding, and abstention."""

    def __init__(self, db: RAGDatabase):
        self.db = db

    def ingest(self, doc_data: dict, *, actor: str = "admin") -> dict:
        return ingest_document(self.db, doc_data, actor=actor)

    def delete(self, doc_id: str, *, actor: str = "admin") -> dict:
        return delete_document(self.db, doc_id, actor=actor)

    def query(
        self,
        question: str,
        *,
        actor: str = "admin",
        allowed_collections: list[str] | None = None,
        collection_filter: str | None = None,
        top_k: int = 5,
        min_confidence: float = 0.20,
        as_of_cutoff: str | None = None,
    ) -> dict:
        if not question or not question.strip():
            raise RAGError("Nonempty question required")
        if detect_prompt_injection(question):
            with self.db.transaction() as db:
                self.db.append_audit(
                    db,
                    actor=actor,
                    action="query_blocked_injection",
                    detail={"q_sha": sha256_hex(question)},
                )
            return {
                "abstained": True,
                "reason": "prompt_injection_rejected",
                "answer": "Request rejected: prompt-injection or data-exfiltration pattern detected.",
                "citations": [],
                "conflicts": [],
                "stale_warnings": [],
                "cache_hit": False,
            }

        acl = sorted(set(allowed_collections or ["*"]))
        acl_digest = sha256_hex(acl)

        with self.db.transaction() as db:
            ver_row = db.execute(
                "SELECT value FROM meta_state WHERE key='index_version'"
            ).fetchone()
            cur_ver = int(ver_row[0]) if ver_row else 1
            cache_key = sha256_hex(
                {
                    "q": question.strip(),
                    "acl": acl_digest,
                    "filter": collection_filter,
                    "top_k": top_k,
                    "min_conf": min_confidence,
                    "cutoff": as_of_cutoff,
                    "ver": cur_ver,
                }
            )
            cached = db.execute(
                "SELECT response_json FROM answer_cache WHERE cache_key=? AND collection_acl_digest=? AND index_version=?",
                (cache_key, acl_digest, cur_ver),
            ).fetchone()
            if cached:
                out = json.loads(cached[0])
                out["cache_hit"] = True
                return out

        index_version, hits = retrieve_hybrid(
            self.db,
            question,
            allowed_collections=acl,
            top_k=top_k,
            collection_filter=collection_filter,
        )

        # Freshness evaluation
        stale_warnings = []
        fresh_hits = []
        for h in hits:
            if as_of_cutoff and h["published_at"] < as_of_cutoff:
                stale_warnings.append({"doc_id": h["doc_id"], "published_at": h["published_at"]})
            fresh_hits.append(h)

        top_score = fresh_hits[0]["score"] if fresh_hits else 0.0
        if not fresh_hits or top_score < min_confidence:
            result = {
                "abstained": True,
                "reason": "insufficient_grounded_evidence",
                "answer": "Abstaining: no sufficiently grounded evidence found within authorized collections.",
                "top_score": float(top_score),
                "citations": [],
                "conflicts": [],
                "stale_warnings": stale_warnings,
                "index_version": index_version,
                "cache_hit": False,
            }
        else:
            conflicts = detect_conflicts(fresh_hits[:3])
            citations = [
                {
                    "chunk_id": h["chunk_id"],
                    "doc_id": h["doc_id"],
                    "version": h["version"],
                    "collection": h["collection"],
                    "source_uri": h["source_uri"],
                    "published_at": h["published_at"],
                    "char_start": h["char_start"],
                    "char_end": h["char_end"],
                    "chunk_sha256": h["chunk_sha256"],
                    "score": round(h["score"], 6),
                    "quote": h["text"],
                }
                for h in fresh_hits
            ]
            lead = citations[0]["quote"]
            conflict_note = (
                f" Note: {len(conflicts)} potential numeric/claim conflict(s) detected across sources."
                if conflicts
                else ""
            )
            result = {
                "abstained": False,
                "reason": "grounded",
                "answer": f"Evidence [{citations[0]['doc_id']} v{citations[0]['version']}]: {lead}{conflict_note}",
                "top_score": float(top_score),
                "citations": citations,
                "conflicts": conflicts,
                "stale_warnings": stale_warnings,
                "index_version": index_version,
                "cache_hit": False,
            }

        with self.db.transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO answer_cache VALUES (?,?,?,?,?)",
                (cache_key, acl_digest, index_version, canonical_json(result), now_utc()),
            )
            self.db.append_audit(
                db,
                actor=actor,
                action="query",
                detail={
                    "abstained": result["abstained"],
                    "citations": len(result["citations"]),
                    "conflicts": len(result["conflicts"]),
                },
            )
        return result
