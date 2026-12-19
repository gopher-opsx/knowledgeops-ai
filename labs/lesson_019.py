import logging
import math
import os
import time

from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("knowledgeops")

logging.getLogger("httpx").setLevel(logging.WARNING)


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    connect_timeout: float
    read_timeout: float
    num_predict: int

    @classmethod
    def from_env(cls) -> "Settings":

        base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://ollama:11434",
        ).strip().rstrip("/")

        parsed = urlsplit(base_url)

        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "OLLAMA_BASE_URL must be an HTTP(S) origin"
            )

        _ = parsed.port

        model = os.getenv(
            "OLLAMA_MODEL",
            "qwen3:4b",
        ).strip()

        if not model:
            raise ValueError("OLLAMA_MODEL must not be empty")

        connect = float(
            os.getenv("OLLAMA_CONNECT_TIMEOUT", "5")
        )

        read = float(
            os.getenv("OLLAMA_READ_TIMEOUT", "180")
        )

        if any(
            not math.isfinite(v) or v <= 0
            for v in (connect, read)
        ):
            raise ValueError(
                "Timeouts must be finite positive numbers"
            )

        num_predict = int(
            os.getenv("OLLAMA_NUM_PREDICT", "1024")
        )

        if num_predict <= 0:
            raise ValueError(
                "OLLAMA_NUM_PREDICT must be positive"
            )

        return cls(
            base_url,
            model,
            connect,
            read,
            num_predict,
        )


class ModelResponseError(Exception):
    pass


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str = Field(min_length=1)


def ask_model(question: str, settings: Settings) -> str:

    payload = {
        "model": settings.model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an infrastructure assistant. "
                    "Answer in two concise sentences."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        "stream": False,
        "think": True,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": settings.num_predict,
        },
    }

    timeout = httpx.Timeout(
        connect=settings.connect_timeout,
        read=settings.read_timeout,
        write=10.0,
        pool=5.0,
    )

    with httpx.Client(
        timeout=timeout,
        trust_env=False,
    ) as client:

        response = client.post(
            f"{settings.base_url}/api/chat",
            json=payload,
        )

        response.raise_for_status()

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelResponseError("invalid_json") from exc

    if not isinstance(data, dict):
        raise ModelResponseError("invalid_response")

    if data.get("done") is not True:
        raise ModelResponseError("incomplete_response")

    if data.get("done_reason") != "stop":
        raise ModelResponseError("unexpected_completion_reason")

    message = data.get("message")

    if not isinstance(message, dict):
        raise ModelResponseError("missing_message")

    answer = message.get("content")

    if not isinstance(answer, str) or not answer.strip():
        raise ModelResponseError("empty_answer")

    return answer.strip()


settings = Settings.from_env()

app = FastAPI(
    title="KnowledgeOps AI",
    version="0.2.0",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:

    question = request.question.strip()

    if not question:
        raise HTTPException(
            422,
            "Question must not be blank",
        )

    started = time.monotonic()

    try:
        answer = ask_model(question, settings)

    except httpx.TimeoutException as exc:

        logger.warning(
            "model_timeout type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            504,
            "Model server timed out",
        ) from exc

    except httpx.ConnectError as exc:

        logger.warning("model_connection_failed")

        raise HTTPException(
            503,
            "Model server unavailable",
        ) from exc

    except httpx.HTTPStatusError as exc:

        logger.warning(
            "model_http_error status=%s",
            exc.response.status_code,
        )

        raise HTTPException(
            502,
            "Model server returned an error",
        ) from exc

    except httpx.RequestError as exc:

        logger.warning(
            "model_transport_error type=%s",
            type(exc).__name__,
        )

        raise HTTPException(
            502,
            "Model communication failed",
        ) from exc

    except ModelResponseError as exc:

        logger.warning(
            "model_response_error reason=%s",
            exc,
        )

        raise HTTPException(
            502,
            "Invalid or incomplete model response",
        ) from exc

    finally:

        logger.info(
            "model_call_elapsed_ms=%.1f",
            (time.monotonic() - started) * 1000,
        )

    return AskResponse(answer=answer)
