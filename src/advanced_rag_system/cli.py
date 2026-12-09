"""CLI entrypoint for Advanced RAG System."""

import argparse
import json
import os
from pathlib import Path

import uvicorn

from .answering import RAGPipeline
from .api import create_app
from .security import AuthStore, RAGDatabase, canonical_json, verify_audit_chain


def main():
    p = argparse.ArgumentParser(description="Project 82: Advanced RAG System")
    p.add_argument(
        "command",
        choices=["init", "ingest", "delete", "query", "audit", "backup", "restore", "serve"],
    )
    p.add_argument("--root", default=os.environ.get("RAG_ROOT", ".local/rag_system"))
    p.add_argument("--file")
    p.add_argument("--out")
    p.add_argument("--legacy-sha256", help="Previously trusted SHA-256 for an unsigned backup")
    p.add_argument("--doc-id")
    p.add_argument("--question")
    p.add_argument("--as-of")
    p.add_argument("--collection")
    p.add_argument("--port", type=int, default=8082)
    args = p.parse_args()

    try:
        db = RAGDatabase(args.root)
        auth = AuthStore(args.root)
        rag = RAGPipeline(db)
        if args.command == "init":
            tokens = auth.initialize()
            result = {"initialized": True, "principals": sorted(tokens)}
        elif args.command == "ingest":
            result = rag.ingest(json.loads(Path(args.file).read_text(encoding="utf-8")))
        elif args.command == "delete":
            result = rag.delete(args.doc_id)
        elif args.command == "query":
            result = rag.query(args.question, collection_filter=args.collection, as_of=args.as_of)
        elif args.command == "audit":
            result = verify_audit_chain(db)
        elif args.command == "backup":
            result = db.backup(args.out)
        elif args.command == "restore":
            result = db.restore(args.file, legacy_sha256=args.legacy_sha256)
        else:
            uvicorn.run(create_app(args.root), host="127.0.0.1", port=args.port, access_log=False)
            return
        print(canonical_json(result))
    except (ValueError, KeyError, OSError) as exc:
        p.exit(2, canonical_json({"error": str(exc)}) + "\n")


if __name__ == "__main__":
    main()
