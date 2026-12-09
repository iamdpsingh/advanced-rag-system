# Source and time admission (v0.3)

The SDK, CLI `query --as-of <UTC>` and POST /v1/query field as_of now support an upper SYSTEM_KNOWN knowledge boundary. A chunk is eligible only after its declared publication AND actual local ingestion timestamp. The SDK returns as_of, knowledge_mode, evidence_snapshot_sha256 and generated_at. Citations include ingested_at separately from publication. These are local system records; they do not certify an upstream provider's raw capture time or the truth/rights of document text. No PUBLIC_HISTORY reconstruction is claimed.

## Access and revisions

Explicit allowed_collections=[] means no access. SDK callers with a non-admin principal must supply explicit entitlements; the API derives them from the authenticated principal. The host-admin SDK default remains privileged. Read current collection authorization before source content, then select the latest admitted version at the cutoff. A document's current deletion or restricted collection takes precedence over historical replay. Historic queries cannot resurrect currently deleted or revoked content. Publication/ingestion metadata lacking valid UTC is excluded rather than treated as ancient or timeless evidence; new ingestion requires aware UTC.

Allowed source content, metadata and index version are read from one SQLite snapshot. Only that admitted text reaches BM25, TF-IDF/LSA, reranking and answer/conflict construction. Chunk integrity is rechecked before a cache hit. Cache keys bind principal, collection permissions/filter, question, ranking options, index version, requested cutoff and the eligible source fingerprint. Newly eligible publication times change the fingerprint even when the index is unchanged. Administrative mutations invalidate caches as before. Same-permission principals do not share answer-cache entries.

## Compatibility and budgets

The older as_of_cutoff field retains its minimum-freshness warning behavior. It is not a historical knowledge boundary: use as_of for that purpose. Existing v0.2 state requires no schema migration; invalid legacy dates stay unavailable until explicitly corrected through normal ingestion. Superseded versions are retained for admitted historical reads. Deletion continues to deny access, rather than promising physical secure erasure. Operators own retention and secure backup of raw data and stores.

Queries support 1–2000 characters, top_k 1–20 and finite confidence 0–1. Explicit collection lists are bounded to 1000; retrieval admits at most 2000 documents/chunks, 1000 versions per document and 8 MB source text before fitting models. Oversized authorized corpora fail visibly rather than silently sampling evidence. HTTP request bodies are limited to 2 MB; invalid typed bodies are redacted. Financial/research /v1/ responses and denials are private/no-store and nosniff. One-character-only corpora use a controlled lexical path when the vectorizer has no vocabulary.

## Reproduce

```sh
uv sync --locked --python 3.12
uv run --locked pytest -q --cov=advanced_rag_system --cov-fail-under=90
uv run --locked rag-system query --question 'capital ratio' --collection finance --as-of 2026-12-01T00:00:00Z
uv run --locked python scripts/smoke.py
uv run --locked python scripts/benchmark.py
```

Frozen synthetic retrieval tests verify software behavior, not universal semantic truth or market forecasting. External free providers still need explicit source rights/coverage, raw capture receipts and parsing qualification before ingestion; optional paid providers are not required. Current operating target is local use with free sources. Key rotation, deletion/retention privacy, deployed load/security tests, broader frozen annotated research evaluation and provider recovery remain part of full-project acceptance.

A historical example cutoff correctly abstains if the source was first ingested after that date. The interface does not backdate local capture to make old observations appear contemporaneously known.
