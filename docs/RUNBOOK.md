# Operational Runbook — Advanced RAG System

## Setup & Commands

```sh
uv sync --locked --python 3.12
uv run rag-system init
uv run rag-system ingest --file doc.json
uv run rag-system query --question "What is the capital ratio?"
uv run rag-system serve --port 8082
```

## Backup, Restore & Audit

- **Backup:** `uv run rag-system backup --out /path/to/bak`
- **Restore:** `uv run rag-system restore --file /path/to/bak`
- **Audit verification:** `uv run rag-system audit` or `GET /v1/audit/verify`

## Standalone-first verification and free operating scope

Follow [current source/evidence](verification/2026-12-09-standalone/REPORT.md). Keep the local deterministic path usable without paid models, data subscriptions or hosted services. Configure only explicitly entitled free source adapters, retain raw capture/coverage/rights evidence and block unknown source permissions. Full standalone acceptance remains open; complete all 15 projects 81–95 before ArthaVenture.
