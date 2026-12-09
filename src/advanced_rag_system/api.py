"""Authenticated FastAPI service for Advanced RAG System with collection ACL isolation."""

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from .answering import RAGPipeline
from .security import AuthStore, RAGDatabase, RAGError, verify_audit_chain


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    collection: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    min_confidence: float = Field(default=0.20, ge=0.0, le=1.0)
    as_of: str | None = None
    as_of_cutoff: str | None = None


def create_app(root: str = ".local/rag_system") -> FastAPI:
    db = RAGDatabase(root)
    auth = AuthStore(root)
    rag = RAGPipeline(db)
    app = FastAPI(title="Advanced RAG System", version="0.3.0")
    app.add_middleware(RequestBodyLimitMiddleware, max_body_size=2_000_000)

    @app.middleware("http")
    async def private_research_responses(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def redacted_request_error(request: Request, exc: RequestValidationError):
        return JSONResponse({"detail": "Invalid request schema"}, status_code=422)

    def require(request: Request, *, admin: bool = False) -> tuple[str, list[str]]:
        header = request.headers.get("authorization", "")
        try:
            return auth.authenticate(header, require_admin=admin)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except RAGError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc

    @app.exception_handler(RAGError)
    async def handle_rag_error(request: Request, exc: RAGError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/health")
    def health():
        with db.transaction() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "component_id": 82, "version": "0.3.0"}

    @app.post("/v1/documents")
    async def ingest(request: Request):
        actor, _ = require(request, admin=True)
        body = await request.json()
        return rag.ingest(body, actor=actor)

    @app.delete("/v1/documents/{doc_id}")
    def delete(doc_id: str, request: Request):
        actor, _ = require(request, admin=True)
        return rag.delete(doc_id, actor=actor)

    @app.post("/v1/query")
    def query(body: QueryRequest, request: Request):
        actor, cols = require(request, admin=False)
        return rag.query(
            body.question,
            actor=actor,
            allowed_collections=cols,
            collection_filter=body.collection,
            top_k=body.top_k,
            min_confidence=body.min_confidence,
            as_of_cutoff=body.as_of_cutoff,
            as_of=body.as_of,
        )

    @app.get("/v1/audit/verify")
    def verify_audit(request: Request):
        require(request, admin=False)
        return verify_audit_chain(db)

    return app
