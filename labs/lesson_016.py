import httpx

BASE_URL = "http://ollama:11434"
MODEL = "qwen3:4b"


def chat(messages: list[dict[str, str]]) -> dict[str, str]:
    payload = {
        "model": MODEL,
        "messages": messages,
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
        raise ValueError("Generation did not complete")

    if data.get("done_reason") != "stop":
        raise ValueError("Incomplete model response")

    message = data["message"]
    content = message["content"]

    if message.get("role") != "assistant":
        raise ValueError("Unexpected message role")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned no answer text")

    return {
        "role": "assistant",
        "content": content.strip(),
    }


def compare_system_prompts() -> None:
    question = "What is a Kubernetes Pod?"

    beginner_messages = [
        {
            "role": "system",
            "content": (
                "Explain Kubernetes to a beginner "
                "in two short sentences."
            ),
        },
        {"role": "user", "content": question},
    ]

    sre_messages = [
        {
            "role": "system",
            "content": (
                "Explain Kubernetes to an experienced SRE "
                "in two concise sentences. Mention shared "
                "networking and one operational consideration."
            ),
        },
        {"role": "user", "content": question},
    ]

    print("\n--- SYSTEM PROMPT COMPARISON ---")
    print(f"Question: {question}")

    print("\nBeginner answer:")
    print(chat(beginner_messages)["content"])

    print("\nSRE answer:")
    print(chat(sre_messages)["content"])


def compare_conversation_history() -> None:
    system_message = {
        "role": "system",
        "content": (
            "You are an infrastructure lab assistant. "
            "Answer briefly using information in the conversation. "
            "If a requested fact is missing, say you do not know it. "
            "Do not invent a namespace."
        ),
    }

    first_message = {
        "role": "user",
        "content": (
            "Our fictional demo namespace is ops-lab-742. "
            "Please acknowledge this information briefly."
        ),
    }

    follow_up = "Which namespace did I provide earlier?"

    history = [system_message, first_message]

    print("\n--- CONVERSATION HISTORY COMPARISON ---")
    print(f"User: {first_message['content']}")

    first_reply = chat(history)
    history.append(first_reply)

    print(f"Assistant: {first_reply['content']}")

    independent_messages = [
        system_message,
        {"role": "user", "content": follow_up},
    ]

    print(f"\nFollow-up question: {follow_up}")

    print("Without history:")
    independent_reply = chat(independent_messages)
    print(independent_reply["content"])

    history.append({
        "role": "user",
        "content": follow_up,
    })

    print("\nWith history:")
    contextual_reply = chat(history)
    history.append(contextual_reply)

    print(contextual_reply["content"])

    print("\nFinal history roles:")
    print([message["role"] for message in history])


if __name__ == "__main__":
    compare_system_prompts()
    compare_conversation_history()
