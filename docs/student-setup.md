# KnowledgeOps AI — Student Installation Guide

## 1. Prerequisites

- Git
- Docker with Docker Compose
- Sufficient RAM and disk space for local models
- Internet access for initial downloads
- Terminal and code editor

A GPU is optional. CPU inference is supported.

No paid cloud account or external AI API is required.

## 2. Clone the repository

```bash
git clone https://github.com/gopher-opsx/knowledgeops-ai.git
cd knowledgeops-ai
```

## 3. Configure credentials

```bash
cp .env.example .env
```

Edit .env and configure strong, separate passwords for:

- POSTGRES_PASSWORD
- POSTGRES_READER_PASSWORD

Never commit the .env file.

## 4. Define the Compose helper

```bash
kc() {
  docker compose \
    -f compose.yaml \
    -f compose.db.yaml \
    -f compose.app.yaml \
    "$@"
}
```

## 5. Start the infrastructure

```bash
kc config --quiet
kc up -d --wait ollama postgres
```

## 6. Download the models

```bash
kc exec ollama ollama pull qwen3:4b
kc exec ollama ollama pull nomic-embed-text:v1.5
kc exec ollama ollama list
```

## 7. Build the application

```bash
kc build api
```

## 8. Ingest the sample documents

```bash
kc run --rm --no-deps ingest
```

Expected: two documents and four chunks.

## 9. Provision the restricted database reader

```bash
kc exec postgres psql -U knowledgeops -d knowledgeops
```

For a fresh database, execute:

```sql
CREATE ROLE knowledgeops_reader LOGIN
  NOSUPERUSER NOCREATEDB NOCREATEROLE
  NOREPLICATION NOBYPASSRLS;

GRANT CONNECT ON DATABASE knowledgeops
TO knowledgeops_reader;

GRANT USAGE ON SCHEMA public
TO knowledgeops_reader;

GRANT SELECT ON public.document_chunks
TO knowledgeops_reader;

\password knowledgeops_reader
```

Enter the POSTGRES_READER_PASSWORD configured in .env.

Exit PostgreSQL:

```sql
\q
```

## 10. Start the application

```bash
kc up -d --no-build --wait api
kc ps
```

## 11. Verify application readiness

```bash
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
```

## 12. Ask an infrastructure question

```bash
curl -fsS --max-time 360 \
  -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which command checks Linux inode usage?"}'
```

Expected:

- Status: citation_checked
- Answer: df -i
- Source: linux-disk-usage.md

## 13. Open the API interface

http://localhost:8000/docs

## 14. Run the evaluation

```bash
mkdir -p .evaluation

kc exec -T api python - \
  < labs/lesson_032.py \
  | tee .evaluation/baseline.jsonl
```

Review generated answers manually.

## 15. Stop and restart

```bash
kc stop
kc up -d --no-build --wait ollama postgres api
```

Models and indexed documents persist across restarts.

## Troubleshooting

| Problem | Action |
|---|---|
| Container startup failure | kc ps |
| Application error | kc logs --tail 100 api |
| Missing models | kc exec ollama ollama list |
| Missing documents | kc run --rm --no-deps ingest |
| Database authentication failure | Verify configured credentials |
| Slow inference | Inspect CPU and memory with docker stats |
| Readiness failure | Inspect model and database availability |

## Limitations

- Local educational deployment.
- Single-chunk retrieval baseline.
- Model output requires human review.
- Citation validation does not guarantee factual correctness.
- Prompt injection immunity is not guaranteed.
- Authentication and tenant isolation are not implemented.

Do not expose the application directly to the public internet.

Do not delete persistent volumes unless intentionally
resetting the environment.
