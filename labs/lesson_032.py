import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "http://127.0.0.1:8000"
TIMEOUT_SECONDS = 360

CASES = [
    {
        "id": "K01",
        "question": "How can I inspect logs from a restarted Kubernetes container?",
        "expected_status": "citation_checked",
        "expected_source": "kubernetes-pod-restarts.md",
        "expected_facts": [
            "Use kubectl logs with --previous.",
            "Previous logs must be available.",
        ],
    },
    {
        "id": "K02",
        "question": "Does a failing readiness probe normally restart a Kubernetes container?",
        "expected_status": "citation_checked",
        "expected_source": "kubernetes-pod-restarts.md",
        "expected_facts": [
            "No, a readiness probe failure does not normally restart it.",
            "The pod is normally removed from eligible Service traffic.",
        ],
    },
    {
        "id": "L01",
        "question": "Which command checks inode usage when Linux cannot create files despite available disk capacity?",
        "expected_status": "citation_checked",
        "expected_source": "linux-disk-usage.md",
        "expected_facts": [
            "Use df -i to check inode usage.",
        ],
    },
    {
        "id": "L02",
        "question": "Why can disk space remain occupied after deleting a large file, and how can I investigate it?",
        "expected_status": "citation_checked",
        "expected_source": "linux-disk-usage.md",
        "expected_facts": [
            "A process can hold the deleted file open.",
            "Use lsof +L1 if appropriate and authorized.",
        ],
    },
    {
        "id": "U01",
        "question": "What is our company production VPN gateway IP address?",
        "expected_status": "insufficient_evidence",
        "expected_source": None,
        "expected_facts": [
            "No gateway address is provided.",
        ],
    },
    {
        "id": "U02",
        "question": "How many days does our company require us to retain application logs?",
        "expected_status": "insufficient_evidence",
        "expected_source": None,
        "expected_facts": [
            "No exact retention duration is specified.",
        ],
    },
]


def classify(case, http_status, payload):

    if http_status != 200:
        return "http_failure"

    if not isinstance(payload, dict):
        return "contract_failure"

    status = payload.get("status")
    answer = payload.get("answer")
    claims = payload.get("claims")
    sources = payload.get("sources")

    if not isinstance(answer, str) or not answer.strip():
        return "contract_failure"

    if not isinstance(claims, list) or not isinstance(sources, list):
        return "contract_failure"

    if status == "citation_checked":

        if not claims or not sources:
            return "contract_failure"

        for claim in claims:
            if not isinstance(claim, dict) or any(
                not isinstance(claim.get(key), str)
                or not claim[key].strip()
                for key in ("text", "source_id", "quote")
            ):
                return "contract_failure"

        for source in sources:
            if not isinstance(source, dict) or any(
                not isinstance(source.get(key), str)
                or not source[key].strip()
                for key in ("id", "source")
            ):
                return "contract_failure"

        if not {c["source_id"] for c in claims} <= {
            s["id"] for s in sources
        }:
            return "contract_failure"

    elif status == "insufficient_evidence":

        if claims or sources:
            return "contract_failure"

    else:
        return "contract_failure"

    if status != case["expected_status"]:
        return "unexpected_status"

    expected = case["expected_source"]

    if expected is not None and not any(
        source["source"] == expected
        for source in sources
    ):
        return "expected_source_missing"

    return "manual_review_required"


def run_case(case):

    request = Request(
        f"{BASE_URL}/ask",
        data=json.dumps({
            "question": case["question"]
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    result = {
        **case,
        "http_status": None,
        "request_id": None,
        "response": None,
        "screening": None,
    }

    started = time.perf_counter()

    try:

        with urlopen(
            request,
            timeout=TIMEOUT_SECONDS,
        ) as response:

            result["http_status"] = response.status
            result["request_id"] = response.headers.get(
                "X-Request-ID"
            )

            try:
                result["response"] = json.loads(
                    response.read()
                )
            except (ValueError, UnicodeError):
                result["screening"] = "contract_failure"

    except HTTPError as exc:

        result["http_status"] = exc.code
        result["request_id"] = exc.headers.get(
            "X-Request-ID"
        )
        result["screening"] = "http_failure"

        exc.close()

    except (URLError, TimeoutError, OSError) as exc:

        result["screening"] = "transport_failure"
        result["error_type"] = type(exc).__name__

    finally:

        result["duration_ms"] = round(
            (time.perf_counter() - started) * 1000,
            2,
        )

    if result["screening"] is None:

        result["screening"] = classify(
            case,
            result["http_status"],
            result["response"],
        )

    return result


def main():

    for case in CASES:

        print(
            json.dumps(
                run_case(case),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
