import httpx

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lesson_015 import ask_model


app = FastAPI(
    title="KnowledgeOps AI",
    version="0.1.0",
)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
    )


class AskResponse(BaseModel):
    answer: str = Field(min_length=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question must not be blank",
        )

    try:
        answer = ask_model(question)

    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Model server timed out",
        ) from exc

    except (
        httpx.HTTPError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        raise HTTPException(
            status_code=502,
            detail="Invalid or unavailable model response",
        ) from exc

    return AskResponse(answer=answer)
