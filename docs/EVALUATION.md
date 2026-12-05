# Evaluation Report — Advanced RAG System (v0.2)

- **Frozen Evaluation Suite (`scripts/benchmark.py`):** Evaluates multi-format (`markdown`, `json`, `xml`, `text`) retrieval across `finance`, `legal`, and `public` collections.
- **Measured Acceptance Gates:**
  - `Recall@3 >= 0.85`
  - `MRR >= 0.75`
  - Unanswerable query abstention accuracy = `1.0`
  - Cross-collection ACL isolation = `1.0`
  - Numeric/claim conflict detection = `1.0`
  - Prompt-injection ingestion & query blocking = `1.0`
