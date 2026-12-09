"""Backup validation must complete before healthy live data can be replaced."""

import sqlite3
from contextlib import closing

import pytest

from advanced_rag_system.security import RAGDatabase, RAGError, verify_audit_chain


@pytest.mark.parametrize(
    "damage", ["audit", "key", "bytes", "version", "schema", "missing", "symlink"]
)
def test_invalid_backup_preserves_live_state(tmp_path, damage):
    db = RAGDatabase(tmp_path / "live")
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="original", detail={})
    backup = tmp_path / "backup"
    db.backup(backup)
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="newer", detail={})
    path = backup / "rag.db.bak"
    if damage == "audit":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("UPDATE audit_events SET action='tampered'")
    elif damage == "key":
        (backup / "audit.key.bak").write_bytes(b"wrong-key")
    elif damage == "bytes":
        path.write_bytes(b"not a SQLite database")
    elif damage == "version":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("PRAGMA user_version=99")
    elif damage == "schema":
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE unexpected(x)")
    elif damage == "missing":
        path.unlink()
    else:
        target = tmp_path / "target"
        path.rename(target)
        path.symlink_to(target)
    before_db = db.db_path.read_bytes()
    before_key = db.hmac_key_path.read_bytes()
    with pytest.raises(RAGError):
        db.restore(backup)
    assert db.db_path.read_bytes() == before_db
    assert db.hmac_key_path.read_bytes() == before_key
    assert verify_audit_chain(db)["valid"]
    assert not list(db.root.glob(".restore-*"))


def test_valid_restore_keeps_audit_key_and_reopens(tmp_path, monkeypatch):
    db = RAGDatabase(tmp_path / "live")
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="original", detail={})
    backup = tmp_path / "backup"
    db.backup(backup)
    key = db.hmac_key_path.read_bytes()
    with db.transaction() as conn:
        db.append_audit(conn, actor="admin", action="newer", detail={})
    monkeypatch.chdir(tmp_path)
    db.restore("backup")
    assert db.hmac_key_path.read_bytes() == key
    db = RAGDatabase(tmp_path / "live")
    with db.transaction() as conn:
        assert [r[0] for r in conn.execute("SELECT action FROM audit_events")] == ["original"]
    assert verify_audit_chain(db)["valid"]


def test_interrupted_publication_rolls_back_live_database(tmp_path, monkeypatch):
    db = RAGDatabase(tmp_path / "live")
    backup = tmp_path / "backup"
    db.backup(backup)
    before = db.db_path.read_bytes()
    original_connect = sqlite3.connect

    class InterruptedConnection(sqlite3.Connection):
        def backup(self, target, **kwargs):
            destination = target.execute("PRAGMA database_list").fetchone()[2]
            if destination == str(db.db_path):

                def interrupt(status, remaining, total):
                    if remaining > 0:
                        raise sqlite3.OperationalError("simulated interrupted publication")

                return super().backup(target, pages=1, progress=interrupt)
            return super().backup(target, **kwargs)

    def connect(*args, **kwargs):
        return original_connect(*args, factory=InterruptedConnection, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    with pytest.raises(RAGError, match="Invalid backup"):
        db.restore(backup)
    assert db.db_path.read_bytes() == before
