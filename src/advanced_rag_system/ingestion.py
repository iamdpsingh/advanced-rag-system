"""Multi-format document parsing, provenance-tracked chunking, updates, and deletions."""

import json
import re
from typing import Literal

import defusedxml.ElementTree as ET
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .security import (
    RAGDatabase,
    RAGError,
    detect_prompt_injection,
    now_utc,
    parse_utc,
    sha256_hex,
)


class DocumentInput(BaseModel):
    """Supported ingestion contract for text, markdown, json, and xml documents."""

    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")
    collection: str = Field(
        default="public", min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_-]{0,63}$"
    )
    format: Literal["text", "markdown", "json", "xml"] = "text"
    source_uri: str = Field(min_length=1, max_length=1024)
    published_at: str = Field(min_length=10, max_length=64)
    content: str = Field(min_length=1, max_length=500_000)
    chunk_size: int = Field(default=400, ge=80, le=2000)
    chunk_overlap: int = Field(default=60, ge=0, le=400)

    @field_validator("published_at")
    @classmethod
    def utc_publication(cls, value):
        return parse_utc(value).isoformat().replace("+00:00", "Z")


def parse_document_text(fmt: str, content: str) -> str:
    """Normalize supported text/markdown/json/xml payloads into clean indexable text."""
    if fmt == "text":
        return content.strip()
    if fmt == "markdown":
        cleaned = re.sub(r"^#{1,6}\s+", "", content, flags=re.MULTILINE)
        return re.sub(r"\s+", " ", cleaned).strip()
    if fmt == "json":
        obj = json.loads(content)
        parts: list[str] = []

        def walk(node, prefix=""):
            if isinstance(node, dict):
                for k, v in sorted(node.items()):
                    walk(v, f"{prefix}.{k}" if prefix else str(k))
            elif isinstance(node, list):
                for item in node:
                    walk(item, prefix)
            elif node is not None:
                parts.append(f"{prefix}: {node}" if prefix else str(node))

        walk(obj)
        return ". ".join(parts).strip()
    if fmt == "xml":
        root = ET.fromstring(content, forbid_dtd=True)
        texts = [t.strip() for t in root.itertext() if t and t.strip()]
        return " ".join(texts).strip()
    raise RAGError(f"Unsupported format '{fmt}'")


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int, str]]:
    """Split text into overlapping sentence/whitespace-aware chunks with exact char spans."""
    if chunk_overlap >= chunk_size:
        raise RAGError("chunk_overlap must be smaller than chunk_size")
    if len(text) <= chunk_size:
        return [(0, len(text), text)]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space > start:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append((start, end, piece))
        if end >= len(text):
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def ingest_document(db_wrapper: RAGDatabase, doc_data: dict, *, actor: str = "admin") -> dict:
    """Ingest or update a document version; quarantine injection payloads; invalidate cache."""
    try:
        doc = DocumentInput.model_validate(doc_data)
    except ValidationError as exc:
        raise RAGError("Invalid document schema or availability metadata") from exc
    hits = detect_prompt_injection(doc.content)
    raw_sha = sha256_hex(doc.content.encode("utf-8"))
    if hits:
        with db_wrapper.transaction() as db:
            db.execute(
                "INSERT INTO quarantine(doc_id, collection, reason, raw_sha256, quarantined_at) VALUES (?,?,?,?,?)",
                (doc.doc_id, doc.collection, "prompt_injection_detected", raw_sha, now_utc()),
            )
            db_wrapper.append_audit(
                db,
                actor=actor,
                action="quarantine_document",
                detail={"doc_id": doc.doc_id, "collection": doc.collection, "patterns": len(hits)},
            )
        raise RAGError("Document quarantined: potential prompt injection or exfiltration detected")

    normalized = parse_document_text(doc.format, doc.content)
    spans = chunk_text(normalized, chunk_size=doc.chunk_size, chunk_overlap=doc.chunk_overlap)
    if not spans:
        raise RAGError("Document produced zero indexable chunks")

    with db_wrapper.transaction() as db:
        row = db.execute(
            "SELECT COALESCE(MAX(version), 0) FROM documents WHERE doc_id=?", (doc.doc_id,)
        ).fetchone()
        new_version = int(row[0]) + 1
        # Mark prior versions inactive
        db.execute("UPDATE documents SET active=0 WHERE doc_id=?", (doc.doc_id,))
        db.execute("UPDATE chunks SET active=0 WHERE doc_id=?", (doc.doc_id,))
        ts = now_utc()
        db.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
            (
                doc.doc_id,
                new_version,
                doc.collection,
                doc.format,
                doc.source_uri,
                doc.published_at,
                raw_sha,
                1,
                ts,
            ),
        )
        for idx, (c_start, c_end, chunk_body) in enumerate(spans):
            chunk_id = f"{doc.doc_id}:v{new_version}:c{idx}"
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    chunk_id,
                    doc.doc_id,
                    new_version,
                    doc.collection,
                    idx,
                    c_start,
                    c_end,
                    chunk_body,
                    doc.published_at,
                    doc.source_uri,
                    sha256_hex(chunk_body.encode("utf-8")),
                    1,
                ),
            )
        idx_ver = db_wrapper.bump_index_version(db)
        db_wrapper.append_audit(
            db,
            actor=actor,
            action="ingest_document",
            detail={
                "doc_id": doc.doc_id,
                "version": new_version,
                "collection": doc.collection,
                "chunks": len(spans),
            },
        )
    return {
        "doc_id": doc.doc_id,
        "version": new_version,
        "collection": doc.collection,
        "chunks": len(spans),
        "index_version": idx_ver,
    }


def delete_document(db_wrapper: RAGDatabase, doc_id: str, *, actor: str = "admin") -> dict:
    """Deactivate a document and all its chunks and invalidate retrieval caches."""
    with db_wrapper.transaction() as db:
        cur = db.execute("UPDATE documents SET active=0 WHERE doc_id=? AND active=1", (doc_id,))
        if cur.rowcount == 0:
            raise RAGError("Active document not found")
        chunk_cur = db.execute("UPDATE chunks SET active=0 WHERE doc_id=?", (doc_id,))
        idx_ver = db_wrapper.bump_index_version(db)
        db_wrapper.append_audit(
            db,
            actor=actor,
            action="delete_document",
            detail={"doc_id": doc_id, "chunks_removed": chunk_cur.rowcount},
        )
    return {
        "doc_id": doc_id,
        "deleted": True,
        "chunks_removed": chunk_cur.rowcount,
        "index_version": idx_ver,
    }
