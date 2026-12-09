import pytest

from advanced_rag_system.security import RAGDatabase as Database
from advanced_rag_system.security import RAGError


@pytest.mark.parametrize("damage", ["missing", "symlink", "mode", "short"])
def test_key_loss_never_reinitializes_or_serves_existing_store(tmp_path, damage):
    db = Database(tmp_path / "live")
    key = db.hmac_key_path
    original = key.read_bytes()
    if damage == "missing":
        key.unlink()
    elif damage == "symlink":
        key.symlink_to(key.rename(tmp_path / "other"))
    elif damage == "mode":
        key.chmod(0o644)
    else:
        key.write_bytes(original[:-1])
    with pytest.raises(RAGError):
        Database(db.root)
    with pytest.raises(RAGError), db.transaction():
        pytest.fail("accessed damaged store")
    with pytest.raises(RAGError):
        db.backup(tmp_path / "snapshot")
    assert not (tmp_path / "snapshot").exists()
    if damage == "missing":
        assert not key.exists()


def test_backup_refuses_overwrite_and_redirect(tmp_path):
    db = Database(tmp_path / "live")
    dest = tmp_path / "backup"
    db.backup(dest)
    saved = {p.name: p.read_bytes() for p in dest.iterdir()}
    redirect = tmp_path / "redirect"
    redirect.symlink_to(dest, target_is_directory=True)
    for path in (dest, redirect):
        with pytest.raises(RAGError):
            db.backup(path)
    assert saved == {p.name: p.read_bytes() for p in dest.iterdir()}
    with pytest.raises(RAGError):
        db.restore(redirect)


def test_changed_key_blocks_open_handle(tmp_path):
    db = Database(tmp_path / "live")
    db.hmac_key_path.write_bytes(b"x" * 32)
    with pytest.raises(RAGError), db.transaction():
        pytest.fail("accepted rotated key")
