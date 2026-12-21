FROM python@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANGSMITH_TRACING=false \
    LANGCHAIN_TRACING_V2=false \
    LANGCHAIN_TRACING=false

WORKDIR /app

COPY requirements.lock.txt ./requirements.lock.txt

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install \
        --timeout 120 \
        --retries 10 \
        -r requirements.lock.txt \
    && python -m pip check

RUN groupadd --gid 10001 knowledgeops \
    && useradd --no-log-init \
       --uid 10001 \
       --gid 10001 \
       --no-create-home \
       --shell /usr/sbin/nologin \
       knowledgeops

COPY lesson_022.py lesson_023.py lesson_025.py ./
COPY lesson_026.py lesson_027.py lesson_028.py ./
COPY knowledgeops_api.py ./

USER 10001:10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "knowledgeops_api:app", "--host", "0.0.0.0", "--port", "8000"]
