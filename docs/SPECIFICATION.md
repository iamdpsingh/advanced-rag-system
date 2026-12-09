# Advanced RAG System — Technical Specification (v0.2)

## Scope & Architecture

Project **82** is a standalone, collection-isolated knowledge retrieval and verification product (MIT licensed, owned by Dhruv Pratap Singh). Supported formats: UTF-8 `text`, `markdown`, `json`, and `xml` (English/Unicode tokenized).

```text
Versioned Documents (Text/MD/JSON/XML) -> Injection Scanner & Provenance Chunker
  -> Immutable SQLite Store (Versions, Deletes, Cache Invalidation, ACLs)
  -> Hybrid Index (Okapi BM25 + TF-IDF/LSA Semantic Cosine + RRF + Reranker)
  -> Grounded Synthesizer (Citations, Conflict Detector, Freshness & Abstention Gate)
  -> FastAPI Service + CLI + Python SDK + HMAC Audit Trail
```

## Measurable Acceptance Criteria

1. **Lifecycle & Provenance:** Every chunk records `(doc_id, version, collection, source_uri, published_at, char_start, char_end, sha256)`; document updates supersede prior versions and deletions purge chunks and invalidate caches.
2. **Access Isolation:** Collection-level RBAC enforces ACL filtering before retrieval, reranking, and cache lookup; explicit empty entitlements deny access and regression tests verify collection isolation.
3. **Adversarial & Grounding Gates:** Prompt-injection payloads (`ignore previous instructions`, system-prompt overrides, secret exfiltration patterns) are flagged/quarantined; unanswerable queries abstain cleanly; conflicting numeric claims across sources are surfaced explicitly.
4. **Evaluation Thresholds (`scripts/benchmark.py`):** On the frozen annotated evaluation suite, `Recall@3 >= 0.85`, `MRR >= 0.75`, `Abstention Accuracy == 1.0`, `Conflict Detection == 1.0`, and `ACL Isolation == 1.0`.

## Limitations & Non-Claims

- Citations establish exact source traceability and lexical/semantic support, not external factual truth.
- Local TF-IDF/LSA dense vectors provide zero-dependency reproducible offline retrieval; external LLM generation endpoints require explicit operator configuration.


## Restore safety correction — 2026-12-05

Restore validates a private staging snapshot (SQLite integrity, foreign keys, exact schema/version and HMAC audit chain) before publishing the database through SQLite's transactional backup API. Invalid backups and interrupted publication leave the live database and audit key unchanged. Restore accepts backups belonging to the existing audit-key identity; it never swaps the live key as part of database publication. A backup with a different key is rejected. Disaster recovery on a new host requires securely provisioning the original private audit key before opening the workspace. Keep keys and backups outside Git.
