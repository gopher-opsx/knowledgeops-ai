import httpx

BASE_URL = "http://ollama:11434"
MODEL = "qwen3:4b"


def ask_model(question: str) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You are an infrastructure assistant. Answer in two concise sentences.",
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
            "num_predict": 1024,
        },
    }

    with httpx.Client(timeout=180.0, trust_env=False) as client:
        response = client.post(
            f"{BASE_URL}/api/chat",
            json=payload,
        )

        response.raise_for_status()
        data = response.json()

    if data.get("done") is not True:
        raise ValueError("Ollama did not complete generation")

    if data.get("done_reason") != "stop":
        raise ValueError("Ollama returned an incomplete response")

    answer = data["message"]["content"]

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Ollama returned no answer text")

    return answer.strip()


if __name__ == "__main__":
    question = "What is a Kubernetes Pod? Explain in two sentences."

    print(f"Question: {question}")
    print(f"Answer: {ask_model(question)}")
