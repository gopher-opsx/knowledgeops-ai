import logging
import time
from uuid import uuid4
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
import psycopg

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, field_validator

from lesson_027 import ModelResponseError, build_graph
from lesson_028 import (
    CitationError,
    generate_structured,
    validate_and_publish,
)


from lesson_022 import EMBEDDING_MODEL, OLLAMA_BASE_URL
from lesson_023 import COLLECTION, connect_db


logger = logging.getLogger("uvicorn.error.knowledgeops")


class AskRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Question must not be blank")

        return value


class Claim(BaseModel):

    text: str
    source_id: str
    quote: str


class Source(BaseModel):

    id: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    distance: float


class AskResponse(BaseModel):

    status: Literal[
        "citation_checked",
        "insufficient_evidence",
    ]

    reason: str | None = None
    answer: str
    claims: list[Claim]
    sources: list[Source]


@asynccontextmanager
async def lifespan(app: FastAPI):

    if not os.getenv("POSTGRES_PASSWORD", "").strip():
        raise RuntimeError("POSTGRES_PASSWORD is required")

    if not os.getenv("OLLAMA_MODEL", "qwen3:4b").strip():
        raise RuntimeError("OLLAMA_MODEL must not be empty")

    app.state.graph = build_graph(
        top_k=1,
        generate_fn=generate_structured,
    )

    yield


app = FastAPI(
    title="KnowledgeOps AI",
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:

    return {"status": "ok"}


@app.post(
    "/ask",
    response_model=AskResponse,
    response_model_exclude_none=True,
)
def ask(request: AskRequest) -> AskResponse:

    try:

        state = app.state.graph.invoke({
            "question": request.question,
        })

        return AskResponse.model_validate(
            validate_and_publish(state)
        )

    except CitationError:

        logger.warning("rag_citation_rejected")

        raise HTTPException(
            502, "Model reference validation failed"
        ) from None

    except ModelResponseError:

        logger.warning("rag_model_response_invalid")

        raise HTTPException(
            502, "Invalid model response"
        ) from None

    except httpx.TimeoutException:

        logger.warning("rag_model_timeout")

        raise HTTPException(
            504, "Model request timed out"
        ) from None

    except httpx.RequestError:

        logger.warning("rag_model_unavailable")

        raise HTTPException(
            503, "Model service unavailable"
        ) from None

    except httpx.HTTPStatusError:

        logger.warning("rag_model_http_error")

        raise HTTPException(
            502, "Model service returned an error"
        ) from None

    except psycopg.OperationalError:

        logger.warning("rag_database_unavailable")

        raise HTTPException(
            503, "Database operation unavailable"
        ) from None

    except psycopg.Error:

        logger.warning("rag_database_error")

        raise HTTPException(
            500, "Database operation failed"
        ) from None

    except Exception as exc:

        logger.error(
            "rag_workflow_failed type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            500, "Knowledge workflow failed"
        ) from None



def check_models() -> bool:

    required = {
        os.getenv("OLLAMA_MODEL", "qwen3:4b").strip(),
        EMBEDDING_MODEL,
    }

    with httpx.Client(
        timeout=3.0,
        trust_env=False,
    ) as client:

        response = client.get(
            f"{OLLAMA_BASE_URL}/api/tags"
        )

        response.raise_for_status()
        data = response.json()

    models = data.get("models") if isinstance(data, dict) else None

    if not isinstance(models, list):
        return False

    installed = {
        item["name"]
        for item in models
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
    }

    return required.issubset(installed)


def check_database() -> bool:

    with connect_db() as conn:

        with conn.cursor() as cur:

            cur.execute(
                "SET statement_timeout = '2000ms'"
            )

            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1
                    FROM public.document_chunks
                    WHERE collection = %s
                      AND embedding_model = %s
                )
                """,
                (COLLECTION, EMBEDDING_MODEL),
            )

            row = cur.fetchone()

    return bool(row and row[0])


@app.get("/ready")
def ready():

    try:
        models_ok = check_models()
    except (httpx.HTTPError, ValueError):
        models_ok = False

    try:
        database_ok = check_database()
    except (psycopg.Error, ValueError):
        database_ok = False

    ready_now = models_ok and database_ok

    return JSONResponse(
        status_code=200 if ready_now else 503,
        content={
            "status": "ready" if ready_now else "not_ready",
            "checks": {
                "models": models_ok,
                "knowledge_database": database_ok,
            },
        },
    )


@app.middleware("http")
async def observe_request(request: Request, call_next):

    request_id = uuid4().hex
    started = time.perf_counter()

    path = request.url.path

    route = (
        path
        if path in {"/health", "/ready", "/ask"}
        else "other"
    )

    status_code = 500

    try:

        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:

        duration_ms = (
            time.perf_counter() - started
        ) * 1000

        if route != "/health" or status_code != 200:

            logger.info(
                "request_complete id=%s route=%s "
                "status=%s duration_ms=%.2f",
                request_id,
                route,
                status_code,
                duration_ms,
            )



@app.exception_handler(RequestValidationError)
async def invalid_request(
    request: Request,
    exc: RequestValidationError,
):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request"},
    )
