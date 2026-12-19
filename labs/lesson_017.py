import json

import httpx

BASE_URL = "http://ollama:11434"
CHAT_URL = f"{BASE_URL}/api/chat"
MODEL = "qwen3:4b"

INCIDENT_NOTE = "The checkout-api Pod is in CrashLoopBackOff."

EXPECTED_INCIDENT = {
    "component": "checkout-api",
    "symptom": "CrashLoopBackOff",
}

INCIDENT_SCHEMA = {
    "type": "object",
    "properties": {
        "component": {"type": "string"},
        "symptom": {"type": "string"},
    },
    "required": ["component", "symptom"],
    "additionalProperties": False,
}


def validate_incident(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    if set(value) != set(INCIDENT_SCHEMA["required"]):
        raise ValueError("Unexpected or missing incident fields")

    if any(
        not isinstance(v, str) or not v.strip()
        for v in value.values()
    ):
        raise ValueError("Incident fields must contain non-empty strings")

    return value


def extract_incident(client: httpx.Client) -> dict[str, str]:
    messages = [
        {
            "role": "system",
            "content": (
                "Extract the component and symptom from the supplied note. "
                "Copy exact values. Do not invent information. "
                "Return only JSON matching this schema: "
                + json.dumps(INCIDENT_SCHEMA)
            ),
        },
        {
            "role": "user",
            "content": INCIDENT_NOTE,
        },
    ]

    payload = {
        "model": MODEL,
        "messages": messages,
        "format": INCIDENT_SCHEMA,
        "stream": False,
        "think": True,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 1024,
        },
    }

    response = client.post(CHAT_URL, json=payload)
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        raise RuntimeError(str(data["error"]))

    if data.get("done") is not True:
        raise RuntimeError("Structured response did not finish")

    if data.get("done_reason") != "stop":
        raise RuntimeError("Structured response is incomplete")

    content = data["message"]["content"]

    incident = validate_incident(json.loads(content))

    if incident != EXPECTED_INCIDENT:
        raise ValueError(
            f"Extraction differs from the lab input: {incident}"
        )

    print(f"Completion: {data['done_reason']}")

    return incident


def stream_answer(
    client: httpx.Client,
    question: str,
) -> str:

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": "Answer in two short sentences.",
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        "stream": True,
        "think": True,
        "options": {
            "temperature": 0,
            "num_ctx": 4096,
            "num_predict": 1024,
        },
    }

    parts: list[str] = []
    finished = False

    with client.stream(
        "POST",
        CHAT_URL,
        json=payload,
    ) as response:

        response.raise_for_status()

        for line in response.iter_lines():

            if not line.strip():
                continue

            event = json.loads(line)

            if "error" in event:
                raise RuntimeError(str(event["error"]))

            content = event.get(
                "message", {}
            ).get("content", "")

            if not isinstance(content, str):
                raise ValueError("Unexpected stream content type")

            if content:
                print(content, end="", flush=True)
                parts.append(content)

            if event.get("done") is True:

                if event.get("done_reason") != "stop":
                    raise RuntimeError("Stream generation incomplete")

                finished = True
                break

    if not finished:
        raise RuntimeError("Stream ended without a done marker")

    answer = "".join(parts)

    if not answer.strip():
        raise ValueError("Stream returned no answer text")

    print()

    return answer


def main() -> None:

    with httpx.Client(
        timeout=180.0,
        trust_env=False,
    ) as client:

        print("--- STRUCTURED RESPONSE ---")
        print(f"Incident: {INCIDENT_NOTE}")

        incident = extract_incident(client)

        print(json.dumps(incident, indent=2))
        print("Validation: PASSED")

        print("\n--- STREAMED RESPONSE ---")

        answer = stream_answer(
            client,
            "What is a Kubernetes Pod?",
        )

        print(
            f"\nStream completed. "
            f"Collected {len(answer)} characters."
        )


if __name__ == "__main__":
    main()
