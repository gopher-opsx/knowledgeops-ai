import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
import psycopg

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from lesson_027 import ModelResponseError, build_graph
from lesson_028 import (
    CitationError,
    generate_structured,
    validate_and_publish,
)


logger = logging.getLogger("knowledgeops.api")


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
