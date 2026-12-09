"""Source admission must precede vector fitting, cache lookup and answer generation."""

import pytest

from advanced_rag_system.answering import RAGPipeline
from advanced_rag_system.security import RAGDatabase, RAGError


def doc(
    name="risk",
    collection="finance",
    text="risk capital ratio is 12 percent",
    published="2026-01-01T00:00:00Z",
):
    return dict(
        doc_id=name,
        collection=collection,
        format="text",
        source_uri="urn:synthetic:" + name,
        published_at=published,
        content=text,
    )


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import advanced_rag_system.ingestion as ingest

    clock = ["2026-01-02T00:00:00Z"]
    monkeypatch.setattr(ingest, "now_utc", lambda: clock[0])
    return RAGPipeline(RAGDatabase(tmp_path / "rag")), clock


def test_empty_acl_never_means_every_collection_even_after_warm_cache(pipeline):
    rag, _ = pipeline
    rag.ingest(doc())
    assert rag.query("risk capital ratio", allowed_collections=["finance"])["citations"]
    result = rag.query("risk capital ratio", allowed_collections=[])
    assert result["abstained"] and not result["citations"]


def test_actual_as_of_excludes_late_publication_before_vector_fit(pipeline, monkeypatch):
    rag, clock = pipeline
    rag.ingest(doc())
    rag.ingest(
        doc("future", text="PRIVATE_FUTURE ratio is 99 percent", published="2026-02-01T00:00:00Z")
    )
    import advanced_rag_system.retrieval as retrieval

    original = retrieval.semantic_cosine_scores

    def checked(question, texts):
        assert all("PRIVATE_FUTURE" not in t for t in texts)
        return original(question, texts)

    monkeypatch.setattr(retrieval, "semantic_cosine_scores", checked)
    result = rag.query(
        "risk capital ratio", allowed_collections=["finance"], as_of="2026-01-03T00:00:00Z"
    )
    assert [c["doc_id"] for c in result["citations"]] == ["risk"]


def test_late_capture_never_backdated_to_publication(pipeline):
    rag, clock = pipeline
    clock[0] = "2026-02-01T00:00:00Z"
    rag.ingest(doc())
    result = rag.query(
        "risk capital ratio", allowed_collections=["finance"], as_of="2026-01-03T00:00:00Z"
    )
    assert result["abstained"] and not result["citations"]


def test_historical_revision_and_current_delete_or_permission_revocation(pipeline):
    rag, clock = pipeline
    rag.ingest(doc())
    clock[0] = "2026-02-02T00:00:00Z"
    rag.ingest(doc(text="risk capital ratio is 14 percent", published="2026-02-01T00:00:00Z"))
    old = rag.query(
        "risk capital ratio", allowed_collections=["finance"], as_of="2026-01-03T00:00:00Z"
    )
    assert old["citations"][0]["version"] == 1 and "12" in old["answer"]
    new = rag.query(
        "risk capital ratio", allowed_collections=["finance"], as_of="2026-02-03T00:00:00Z"
    )
    assert new["citations"][0]["version"] == 2
    rag.ingest(
        doc(
            collection="private",
            text="risk capital ratio private revision",
            published="2026-02-02T00:00:00Z",
        )
    )
    assert rag.query(
        "risk capital ratio", allowed_collections=["finance"], as_of="2026-01-03T00:00:00Z"
    )["abstained"]
    rag.delete("risk")
    assert rag.query("risk capital ratio", allowed_collections=["*"], as_of="2026-01-03T00:00:00Z")[
        "abstained"
    ]


def test_dated_cache_not_shared_across_actor_cutoff_or_entitlement(pipeline):
    rag, _ = pipeline
    rag.ingest(doc())
    args = dict(allowed_collections=["finance"], as_of="2026-01-03T00:00:00Z")
    assert not rag.query("risk capital ratio", actor="one", **args)["cache_hit"]
    assert rag.query("risk capital ratio", actor="one", **args)["cache_hit"]
    assert not rag.query("risk capital ratio", actor="two", **args)["cache_hit"]
    assert rag.query(
        "risk capital ratio", actor="one", allowed_collections=[], as_of=args["as_of"]
    )["abstained"]
    assert rag.query(
        "risk capital ratio",
        actor="one",
        allowed_collections=["finance"],
        as_of="2025-01-01T00:00:00Z",
    )["abstained"]


@pytest.mark.parametrize("when", ["2026-01-01", "2026-01-01T01:00:00+01:00", "nonsense"])
def test_cutoff_requires_aware_utc(pipeline, when):
    rag, _ = pipeline
    with pytest.raises((ValueError, RAGError)):
        rag.query("risk", allowed_collections=["finance"], as_of=when)


def test_explicit_empty_auth_configuration_does_not_create_an_admin(tmp_path):
    from advanced_rag_system.security import AuthStore

    with pytest.raises(RAGError, match="nonempty"):
        AuthStore(tmp_path / "empty").initialize({})


def test_current_time_cache_rechecks_newly_eligible_publication(pipeline, monkeypatch):
    import advanced_rag_system.answering as answering

    rag, _ = pipeline
    rag.ingest(doc(published="2026-02-01T00:00:00Z"))
    monkeypatch.setattr(answering, "now_utc", lambda: "2026-01-03T00:00:00Z")
    assert rag.query("risk capital ratio", allowed_collections=["finance"])["abstained"]
    monkeypatch.setattr(answering, "now_utc", lambda: "2026-02-03T00:00:00Z")
    result = rag.query("risk capital ratio", allowed_collections=["finance"])
    assert not result["abstained"] and not result["cache_hit"]


def test_real_api_empty_acl_and_as_of_are_enforced(tmp_path):
    from fastapi.testclient import TestClient

    from advanced_rag_system.api import create_app
    from advanced_rag_system.security import AuthStore

    root = tmp_path / "api"
    tokens = AuthStore(root).initialize(
        {
            "admin": {"role": "admin", "collections": ["*"]},
            "empty": {"role": "reader", "collections": []},
        }
    )
    with TestClient(create_app(str(root))) as client:
        admin = {"Authorization": "Bearer " + tokens["admin"]}
        assert client.post("/v1/documents", headers=admin, json=doc()).status_code == 200
        denied = client.post(
            "/v1/query",
            headers={"Authorization": "Bearer " + tokens["empty"]},
            json={"question": "risk capital ratio"},
        )
        assert denied.status_code == 200 and denied.json()["abstained"]
        assert denied.headers["cache-control"] == "private, no-store"
        historical = client.post(
            "/v1/query",
            headers=admin,
            json={"question": "risk capital ratio", "as_of": "2020-01-01T00:00:00Z"},
        )
        assert historical.status_code == 200 and historical.json()["abstained"]
        bad = client.post(
            "/v1/query", headers=admin, json={"question": "PRIVATE QUESTION", "top_k": 999}
        )
        assert bad.status_code == 422 and "PRIVATE QUESTION" not in bad.text
        huge = client.post("/v1/documents", headers=admin, content=b"x" * 2000001)
        assert huge.status_code == 413


def test_integrity_is_rechecked_before_serving_a_cached_answer(pipeline):
    rag, _ = pipeline
    rag.ingest(doc())
    assert rag.query("risk capital ratio", allowed_collections=["finance"])["citations"]
    with rag.db.transaction() as connection:
        connection.execute("UPDATE chunks SET text='TAMPERED PRIVATE DATA'")
    with pytest.raises(RAGError, match="integrity"):
        rag.query("risk capital ratio", allowed_collections=["finance"])


def test_invalid_legacy_availability_fails_closed(pipeline):
    rag, _ = pipeline
    rag.ingest(doc())
    with rag.db.transaction() as connection:
        connection.execute("UPDATE documents SET created_at='not-a-timestamp'")
    assert rag.query("risk capital ratio", allowed_collections=["finance"])["abstained"]


@pytest.mark.parametrize(
    "args",
    [
        {"top_k": 0},
        {"top_k": True},
        {"min_confidence": float("nan")},
        {"allowed_collections": "finance"},
        {"allowed_collections": ["../../private"]},
        {"actor": "unconfigured"},
    ],
)
def test_sdk_budget_and_explicit_permissions_are_not_bypassed(pipeline, args):
    rag, _ = pipeline
    with pytest.raises(RAGError):
        rag.query("risk capital ratio", **args)


def test_empty_vector_vocabulary_produces_controlled_lexical_evidence(pipeline):
    rag, _ = pipeline
    rag.ingest(doc(text="x y z"))
    result = rag.query("x", allowed_collections=["finance"], min_confidence=0)
    assert result["citations"][0]["quote"] == "x y z"


def test_oversized_authorized_document_inventory_rejects_before_ranking(pipeline):
    rag, _ = pipeline
    with rag.db.transaction() as connection:
        connection.executemany(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    f"d{index}",
                    1,
                    "finance",
                    "text",
                    "urn:synthetic",
                    "2026-01-01T00:00:00Z",
                    "0" * 64,
                    1,
                    "2026-01-02T00:00:00Z",
                )
                for index in range(2001)
            ],
        )
    with pytest.raises(RAGError, match="document budget"):
        rag.query("risk", allowed_collections=["finance"])


def test_oversized_revision_history_is_not_silently_truncated(pipeline):
    rag, _ = pipeline
    rag.ingest(doc())
    with rag.db.transaction() as connection:
        connection.executemany(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    "risk",
                    version,
                    "finance",
                    "text",
                    "urn:synthetic",
                    "2026-01-01T00:00:00Z",
                    "0" * 64,
                    0,
                    "2026-01-02T00:00:00Z",
                )
                for version in range(2, 1002)
            ],
        )
    with pytest.raises(RAGError, match="version-history budget"):
        rag.query("risk", allowed_collections=["finance"])
