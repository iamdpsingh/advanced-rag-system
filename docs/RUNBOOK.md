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

## Signed database snapshots

New backups contain `rag.db.bak` and a private signed `manifest.json`. The manifest binds the exact file size and SHA-256 to the workspace audit key. Backups exclude that key. Preserve the original workspace key in a separate trusted location. The backup covers the SQLite data, and operator auth files remain separate.

```sh
uv run --locked rag-system backup --root .local/rag_system --out .local/backup-001
uv run --locked rag-system restore --root .local/rag_system --file .local/backup-001
uv run --locked rag-system audit --root .local/rag_system
```

Use a new backup directory. Restore validates the manifest and copies at most one gigabyte of main database bytes into private staging before opening SQLite. It does not read external WAL or journal files. It verifies SQLite, schema, foreign-key and audit integrity before replacing live data. Leave space for staging and the live rollback journal. A complete older backup can roll data back, so confirm the intended snapshot before restore and stop other operators during recovery.

Older unsigned backups that include `audit.key.bak` require `--legacy-sha256` with the checksum recorded at backup creation or obtained independently from a trusted record. Recomputing the checksum from an untrusted copy does not supply provenance. Legacy recovery requires the same live key. After a successful legacy restore, create a new signed backup. Protect or retire old backups that include the key. If the key itself may have been exposed, signatures made with it cannot establish provenance.

Validate recovery against a private disposable workspace before real use. Run `uv run --locked pytest tests/test_restore_regressions.py` to reproduce tampering, cross-key denial, legacy compatibility and interrupted restore cases.
