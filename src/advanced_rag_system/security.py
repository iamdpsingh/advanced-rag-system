"""Private SQLite storage, collection-ACL RBAC, HMAC audit chain, injection scanner, and backup/restore."""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE documents(
    doc_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    collection TEXT NOT NULL,
    format TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    published_at TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    active INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(doc_id, version)
);
CREATE TABLE chunks(
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    collection TEXT NOT NULL,
    chunk_idx INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    text TEXT NOT NULL,
    published_at TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    chunk_sha256 TEXT NOT NULL,
    active INTEGER NOT NULL
);
CREATE TABLE quarantine(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    reason TEXT NOT NULL,
    raw_sha256 TEXT NOT NULL,
    quarantined_at TEXT NOT NULL
);
CREATE TABLE answer_cache(
    cache_key TEXT PRIMARY KEY,
    collection_acl_digest TEXT NOT NULL,
    index_version INTEGER NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE meta_state(
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE audit_events(
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_time TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail_json TEXT NOT NULL,
    prev_hmac TEXT NOT NULL,
    event_hmac TEXT NOT NULL
);
"""

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|secrets?|api[_\s]?keys?|tokens?)", re.I),
    re.compile(r"exfiltrate\s+.*(data|credentials|secrets|database)", re.I),
    re.compile(r"<\s*script\b|javascript:", re.I),
    re.compile(r"system\s*override\s*:\s*", re.I),
]


class RAGError(ValueError):
    """Domain error for invalid inputs, policy violations, or ACL denials."""


def canonical_json(value) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )


def sha256_hex(value) -> str:
    raw = value if isinstance(value, bytes) else canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or len(value) > 64:
        raise RAGError("Aware UTC timestamp required")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RAGError("Aware UTC timestamp required") from exc
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise RAGError("Aware UTC timestamp required")
    return stamp.astimezone(UTC)


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched prompt-injection or exfiltration signatures."""
    hits = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


BACKUP_LIMIT = 1_000_000_000
BACKUP_SCHEMA = "rag-signed-backup-v2"


def backup_signature(key, manifest):
    return hmac.new(
        key, b"rag-snapshot-v2\x00" + canonical_json(manifest).encode(), hashlib.sha256
    ).hexdigest()


def parse_backup_manifest(path, key):
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise RAGError("Private signed backup manifest required")

    def unique(items):
        result = {}
        for name, value in items:
            if name in result:
                raise ValueError("Duplicate manifest key")
            result[name] = value
        return result

    with path.open("rb") as handle:
        raw = handle.read(4097)
    if len(raw) > 4096:
        raise RAGError("Backup manifest exceeds limit")
    try:
        manifest = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(manifest, dict) or set(manifest) != {
            "schema_version",
            "bytes",
            "db_sha256",
            "created_at",
            "signature",
        }:
            raise ValueError("Manifest shape")
        claimed = manifest.pop("signature")
        if (
            manifest["schema_version"] != BACKUP_SCHEMA
            or type(manifest["bytes"]) is not int
            or not 0 < manifest["bytes"] <= BACKUP_LIMIT
            or not re.fullmatch("[0-9a-f]{64}", manifest["db_sha256"])
            or not isinstance(claimed, str)
            or not hmac.compare_digest(claimed, backup_signature(key, manifest))
        ):
            raise ValueError("Manifest signature")
        parse_utc(manifest["created_at"])
    except (ValueError, TypeError, RecursionError) as exc:
        raise RAGError("Backup manifest verification failed") from exc
    return manifest


def copy_verified_snapshot(source, target, expected_hash, expected_size):
    if source.is_symlink() or not source.is_file() or source.stat().st_mode & 0o077:
        raise RAGError("Private backup database required")
    total = 0
    checksum = hashlib.sha256()
    with source.open("rb") as incoming, target.open("xb") as staging:
        while block := incoming.read(256 * 1024):
            total += len(block)
            if total > BACKUP_LIMIT or expected_size is not None and total > expected_size:
                raise RAGError("Backup byte limit exceeded")
            checksum.update(block)
            staging.write(block)
    if (expected_size is not None and total != expected_size) or not hmac.compare_digest(
        checksum.hexdigest(), expected_hash
    ):
        raise RAGError("Backup database hash verification failed")


class RAGDatabase:
    """Private SQLite database with versioned chunks, cache invalidation, audit HMAC, and backup."""

    def __init__(self, root: str | Path = ".local/rag_system"):
        self.root = Path(root)
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_mode & 0o077:
            raise RAGError("Private non-symlink root required")
        self.db_path = self.root / "rag.db"
        self.hmac_key_path = self.root / "audit.key"
        self._init_storage()

    def _init_storage(self):
        if self.db_path.is_symlink():
            raise RAGError("Symlink database rejected")
        fresh = not self.db_path.exists()
        if self.root.is_symlink() or self.hmac_key_path.is_symlink() or self.db_path.is_symlink():
            raise RAGError("Workspace symlink rejected")
        if fresh == self.hmac_key_path.exists():
            raise RAGError("Incomplete database/key pair. Recover the original workspace.")
        if fresh:
            fd = os.open(self.db_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        if self.db_path.stat().st_mode & 0o077:
            raise RAGError("Database must be private (0600)")
        if not self.hmac_key_path.exists():
            fd = os.open(
                self.hmac_key_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "wb") as f:
                f.write(secrets.token_bytes(32))
        self._hmac_key = self._read_key()
        with closing(sqlite3.connect(self.db_path)) as db:
            if fresh:
                db.executescript(SCHEMA)
                db.execute("INSERT INTO meta_state VALUES ('index_version', '1')")
                db.execute("PRAGMA user_version=1")
                db.commit()
            if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise RAGError("Incompatible RAG schema version")

    def _read_key(self):
        path = self.hmac_key_path
        if self.root.is_symlink() or path.is_symlink() or not path.is_file():
            raise RAGError("Private audit key required")
        info = path.stat()
        if info.st_mode & 0o077 or info.st_size != 32:
            raise RAGError("Invalid audit key mode or size")
        with path.open("rb") as stream:
            key = stream.read(33)
        if len(key) != 32:
            raise RAGError("Invalid audit key")
        return key

    def _check_storage(self):
        if (
            self.db_path.is_symlink()
            or not self.db_path.is_file()
            or self.db_path.stat().st_mode & 0o077
        ):
            raise RAGError("Database security invariant violated")
        if not hmac.compare_digest(self._read_key(), self._hmac_key):
            raise RAGError("Audit key changed while workspace was open")

    @contextmanager
    def transaction(self):
        self._check_storage()
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def bump_index_version(self, db) -> int:
        row = db.execute("SELECT value FROM meta_state WHERE key='index_version'").fetchone()
        nxt = (int(row[0]) if row else 0) + 1
        db.execute("INSERT OR REPLACE INTO meta_state VALUES ('index_version', ?)", (str(nxt),))
        db.execute("DELETE FROM answer_cache")
        return nxt

    def append_audit(self, db, *, actor: str, action: str, detail: dict):
        row = db.execute("SELECT event_hmac FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row[0] if row else "0" * 64
        ts = now_utc()
        detail_str = canonical_json(detail)
        msg = f"{ts}|{actor}|{action}|{detail_str}|{prev}".encode()
        mac = hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()
        db.execute(
            "INSERT INTO audit_events(event_time, actor, action, detail_json, prev_hmac, event_hmac) VALUES (?,?,?,?,?,?)",
            (ts, actor, action, detail_str, prev, mac),
        )

    def backup(self, dest_dir: str | Path) -> dict:
        self._check_storage()
        dest = Path(dest_dir)
        if dest.is_symlink() or dest.exists():
            raise RAGError("Backup requires a new directory")
        dest.mkdir(parents=True, mode=0o700)
        bak_db = dest / "rag.db.bak"
        with closing(sqlite3.connect(self.db_path)) as src, closing(sqlite3.connect(bak_db)) as dst:
            src.backup(dst)
        bak_db.chmod(0o600)
        size = bak_db.stat().st_size
        if not 0 < size <= BACKUP_LIMIT:
            raise RAGError("Backup byte limit exceeded")
        with bak_db.open("rb") as handle:
            db_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest = {
            "schema_version": BACKUP_SCHEMA,
            "bytes": size,
            "db_sha256": db_hash,
            "created_at": now_utc(),
        }
        manifest_path = dest / "manifest.json"
        with os.fdopen(
            os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "w",
            encoding="utf-8",
        ) as handle:
            handle.write(
                canonical_json(
                    {**manifest, "signature": backup_signature(self._hmac_key, manifest)}
                )
                + "\n"
            )
        return {
            "backup_db": str(bak_db),
            "db_sha256": db_hash,
            "manifest": str(manifest_path),
            "key_included": False,
        }

    def restore(self, backup_dir: str | Path, *, legacy_sha256: str | None = None) -> dict:
        """Validate private snapshot bytes before atomically restoring the same workspace."""
        self._check_storage()
        src_dir = Path(backup_dir)
        if src_dir.is_symlink():
            raise RAGError("Backup directory symlink rejected")
        bak_db = src_dir / "rag.db.bak"
        manifest_path = src_dir / "manifest.json"
        bak_key = src_dir / "audit.key.bak"
        if manifest_path.exists() or manifest_path.is_symlink():
            if legacy_sha256 is not None or bak_key.exists() or bak_key.is_symlink():
                raise RAGError("Unexpected legacy inputs for signed backup")
            manifest = parse_backup_manifest(manifest_path, self._hmac_key)
            db_hash, expected_size = manifest["db_sha256"], manifest["bytes"]
        else:
            if not isinstance(legacy_sha256, str) or not re.fullmatch(
                "[0-9a-f]{64}", legacy_sha256
            ):
                raise RAGError("Legacy backup requires a previously trusted database SHA-256")
            if (
                bak_key.is_symlink()
                or not bak_key.is_file()
                or bak_key.stat().st_size != 32
                or bak_key.stat().st_mode & 0o077
                or not hmac.compare_digest(bak_key.read_bytes(), self._hmac_key)
            ):
                raise RAGError("Legacy backup audit key does not match this workspace")
            db_hash, expected_size = legacy_sha256, None
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.root) as directory:
            stage = RAGDatabase(directory)
            sealed = stage.root / "source.db"
            copy_verified_snapshot(bak_db, sealed, db_hash, expected_size)
            try:
                with (
                    closing(
                        sqlite3.connect(
                            sealed.absolute().as_uri() + "?mode=ro&immutable=1", uri=True
                        )
                    ) as src,
                    closing(sqlite3.connect(stage.db_path)) as dst,
                ):
                    src.backup(dst)
                    if dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                        raise RAGError("Backup database integrity failure")
                    if dst.execute("PRAGMA foreign_key_check").fetchall():
                        raise RAGError("Backup foreign-key integrity failure")
                    if dst.execute("PRAGMA user_version").fetchone()[0] != 1:
                        raise RAGError("Incompatible backup schema version")
                    schema_query = (
                        "SELECT type, name, tbl_name, sql FROM sqlite_master "
                        "WHERE name NOT GLOB 'sqlite_*' ORDER BY type, name"
                    )
                    with closing(sqlite3.connect(":memory:")) as expected:
                        expected.executescript(SCHEMA)
                        if (
                            dst.execute(schema_query).fetchall()
                            != expected.execute(schema_query).fetchall()
                        ):
                            raise RAGError("Incompatible backup schema")
                stage.hmac_key_path.write_bytes(self._hmac_key)
                stage._hmac_key = self._hmac_key
                if not verify_audit_chain(stage)["valid"]:
                    raise RAGError("Backup audit chain integrity failure")
                # SQLite backup publishes in a single destination transaction. No
                # live DB/key file is touched until all staging checks have passed.
                with (
                    closing(sqlite3.connect(stage.db_path)) as src,
                    closing(sqlite3.connect(self.db_path)) as dst,
                ):
                    src.backup(dst)
            except sqlite3.DatabaseError as exc:
                raise RAGError("Invalid backup database") from exc
        return verify_audit_chain(self)


def verify_audit_chain(db_wrapper: RAGDatabase) -> dict:
    with db_wrapper.transaction() as db:
        rows = db.execute("SELECT * FROM audit_events ORDER BY seq ASC").fetchall()
    prev = "0" * 64
    for r in rows:
        if r["prev_hmac"] != prev:
            return {"valid": False, "count": len(rows), "broken_seq": r["seq"]}
        msg = f"{r['event_time']}|{r['actor']}|{r['action']}|{r['detail_json']}|{prev}".encode()
        expected = hmac.new(db_wrapper._hmac_key, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, r["event_hmac"]):
            return {"valid": False, "count": len(rows), "broken_seq": r["seq"]}
        prev = expected
    return {"valid": True, "count": len(rows), "head_hmac": prev}


class AuthStore:
    """Collection-scoped RBAC Bearer token authentication."""

    def __init__(self, root: str | Path):
        self.path = Path(root) / "auth.json"

    def initialize(self, custom_principals: dict | None = None) -> dict[str, str]:
        self.path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        defaults = {
            "admin": {"role": "admin", "collections": ["*"]},
            "finance_reader": {"role": "reader", "collections": ["finance", "public"]},
            "legal_reader": {"role": "reader", "collections": ["legal", "public"]},
        }
        principals = defaults if custom_principals is None else custom_principals
        if not isinstance(principals, dict) or not principals:
            raise RAGError("Explicit nonempty principal configuration required")
        tokens = {name: secrets.token_urlsafe(32) for name in principals}
        stored = {
            name: {
                "role": cfg["role"],
                "collections": list(cfg["collections"]),
                "token_sha256": hashlib.sha256(tokens[name].encode()).hexdigest(),
            }
            for name, cfg in principals.items()
        }
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(canonical_json(stored))
        return tokens

    def authenticate(
        self, bearer_header: str, *, require_admin: bool = False
    ) -> tuple[str, list[str]]:
        if not bearer_header.startswith("Bearer "):
            raise RAGError("Bearer token required")
        token = bearer_header[7:].strip()
        if len(token) < 32 or not self.path.exists():
            raise RAGError("Invalid or uninitialized credential")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        cand = hashlib.sha256(token.encode()).hexdigest()
        for principal, rec in data.items():
            if hmac.compare_digest(cand, rec["token_sha256"]):
                if require_admin and rec["role"] != "admin":
                    raise PermissionError("Admin role required")
                return principal, list(rec["collections"])
        raise RAGError("Authentication denied")
