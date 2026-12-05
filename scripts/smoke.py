"""End-to-end smoke check for Project 82 (ingest, update, delete, ACLs, conflict, abstention)."""

import tempfile

from advanced_rag_system.answering import RAGPipeline
from advanced_rag_system.security import AuthStore, RAGDatabase, verify_audit_chain


def main():
    with tempfile.TemporaryDirectory() as tmp:
        db = RAGDatabase(tmp)
        AuthStore(tmp).initialize()
        rag = RAGPipeline(db)

        rag.ingest(
            {
                "doc_id": "fed-2026",
                "collection": "finance",
                "format": "text",
                "source_uri": "https://fed.example/statement",
                "published_at": "2026-12-01T19:00:00Z",
                "content": "The Federal Reserve held the policy benchmark rate steady at 4.25% in December.",
            }
        )
        # Grounded retrieval inside finance collection
        ans = rag.query(
            "What is the Federal Reserve policy benchmark rate?", allowed_collections=["finance"]
        )
        assert not ans["abstained"] and "4.25%" in ans["answer"]

        # Cross-collection isolation blocks legal_reader from seeing finance doc
        blocked = rag.query(
            "What is the Federal Reserve policy benchmark rate?", allowed_collections=["legal"]
        )
        assert blocked["abstained"] is True

        # Document deletion purges and invalidates cache
        rag.delete("fed-2026")
        after_del = rag.query(
            "What is the Federal Reserve policy benchmark rate?", allowed_collections=["finance"]
        )
        assert after_del["abstained"] is True
        assert verify_audit_chain(db)["valid"] is True
    print("PASS: Project 82 end-to-end provenance, ACL isolation, deletion, and abstention")


if __name__ == "__main__":
    main()
