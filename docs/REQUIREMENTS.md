# Advanced RAG System — full-project requirements

Status: an in-progress v0.3 local release has verified software increments; broader full-project acceptance remains pending. These requirements are not a certification of completion. See the central 2026-12-05 defect-fix verification for exact tested sources and supported limits.

## Product capability


The standalone knowledge product must ingest supported source types; preserve provenance and versions; handle source updates/deletions; index and retrieve relevant evidence; rerank/contextualise it; produce source-linked answers; and evaluate claim support, conflicts, freshness and abstention. Specify supported modalities/languages, source connectors, access model and evaluation domains rather than implying universal document support.

Enforce permissions at retrieval and answer boundaries, including cross-user/collection isolation and cache handling. Evaluate retrieval quality, grounded answers, source/citation correctness, unanswerable/conflicting/stale questions and changes/deletions with a frozen annotated evaluation set. Test malicious documents/prompt injection, data exfiltration attempts, reindex/recovery, provider failures, quotas and declared load/cost/latency budgets. A citation indicates traceability and support to assess, not automatic factual truth.

Candidate reuse: 68 ingestion, 70/71/72 provenance/storage/quality/time-aware data, 73 serving and 75/76 IAM/audit where their contracts fit. The project still needs its own complete query/admin workflows and standalone deployment path; it cannot assume all existing contracts are compatible.

## Shared release acceptance


Each project needs its own supported product scope, usable end-to-end interfaces, installation and operation path, persistent state where applicable, documented contracts, examples and independent acceptance evidence. A library/CLI skeleton, canned demo, untrained model, thin orchestration wrapper, or the original components' bounded local v0.1 gates alone cannot establish full-project completion. Prototype milestones must remain explicitly partial.

Before calling a project complete, record the agreed product/release requirements and demonstrate every required capability. Include:

- Independently reproducible installation, pinned dependencies/configuration, usable user/admin and integration interfaces appropriate to the product, and end-to-end workflows using declared supported sources/models/tools. Record external service prerequisites and mock/synthetic limits.
- Versioned data/model/index/experiment state, migrations, idempotency/checkpoint/retry behavior, defined failure handling and tested recovery/backup/restore or rollback where applicable.
- Identity and resource permissions, secrets handling, isolation and least-privilege tool/data access, malicious input/prompt-injection handling, audit trails and model/provider/data licensing records.
- Independent functional, model-quality and adversarial evaluations, frozen versioned evaluation sets and baselines, explicit acceptance thresholds, regression suites, repeatable CI and real compatible integration tests. Passing software assertions alone is not an empirical-quality result.
- Measured latency/throughput/cost/resource limits under declared workloads, health/telemetry, failure and recovery drills, operational runbooks, release notes and a reproducible deployment path in an agreed test environment. Do not infer production readiness at an untested scale or topology.
- User/developer documentation, supported/deferred features, source/evidence-linked reports and the exact tested commit. Record the verified public repository URL and completion evidence centrally only when available.

A suitable user interface may be a web application, CLI, API/SDK, or combination selected from real user workflows. This scope update does not silently select a stack or authorize live trading, public service deployment, third-party messaging, production credentials or arbitrary external actions. Those remain separately scoped operational actions.

