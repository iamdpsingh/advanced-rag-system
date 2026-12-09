# Advanced RAG System

Component/project **82** of the Global Financial Intelligence & Quantitative Trading Platform — a standalone, collection-isolated knowledge retrieval, reranking, and claim-verification system.

## Capabilities

- **Multi-Format Provenance Ingestion:** Parses UTF-8 `text`, `markdown`, `json`, and `xml` (`defusedxml`) into overlapping chunks with exact character spans, `doc_id`, `version`, `source_uri`, `published_at`, and SHA-256 digests. Supports versioned updates and deletions with automatic cache invalidation.
- **Hybrid Retrieval & Reranking:** Combines Okapi BM25 + TF-IDF/LSA semantic cosine similarity via Reciprocal Rank Fusion (RRF) and query-coverage reranking.
- **Collection ACL Isolation & Security:** Enforces per-principal collection ACLs prior to retrieval and cache lookup, scans for prompt injection and exfiltration patterns, logs an HMAC-SHA256 audit chain, and provides FastAPI + CLI + SDK interfaces.
- **Grounding, Conflicts & Abstention:** Surfaces cross-document numeric conflicts, staleness warnings, and abstains cleanly when evidence falls below `min_confidence`.

[Technical Specification](docs/SPECIFICATION.md) · [Evaluation](docs/EVALUATION.md) · [Runbook](docs/RUNBOOK.md) · [Requirements](docs/REQUIREMENTS.md)

## Quickstart & Verification

```sh
uv sync --locked --python 3.12
uv run ruff check .
uv run pytest -q --cov=advanced_rag_system --cov-fail-under=90
uv run python scripts/smoke.py
uv run python scripts/benchmark.py
```

## Owner and License

Owned and maintained by **Dhruv Pratap Singh**. [GitHub](https://github.com/iamdpsingh) · [LinkedIn](https://in.linkedin.com/in/dhruvpratapsingh30) · [Portfolio](https://iamdpsingh.vercel.app/).

[MIT License](LICENSE).

## Time-aware and fail-closed source access (v0.3)

[Source/time admission](docs/TEMPORAL_RETRIEVAL.md) describes explicit empty entitlements, source filtering before ranking/cache lookup, historical version selection, current deletion/revocation protection, principal/snapshot-bound caches and request/privacy limits. Use `as_of` for an upper knowledge cutoff; the older `as_of_cutoff` remains a minimum-freshness warning. Local extractive research needs no paid service.

## Audit key recovery

Create each backup in a new private directory. Reusing a destination or redirecting it through a symlink fails. Store backups securely because they include the audit key. A partial backup directory after an interruption should be set aside and a fresh destination used.

The database and its original 32-byte key must stay together. If either is missing, stop the service and recover the original pair from trusted storage. Keep the key private (0600). Never substitute a newly generated key. An open session rejects key changes. Reopen and verify the audit chain after recovery. This check cannot authenticate a replacement database and key supplied together by a compromised host.

Run `uv run --locked pytest tests/test_key_integrity.py tests/test_restore_regressions.py` for key-loss, permissions, overwrite and recovery checks.
