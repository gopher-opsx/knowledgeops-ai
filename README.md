# KnowledgeOps AI

**A private, locally deployed infrastructure knowledge assistant using retrieval-augmented generation (RAG).**

KnowledgeOps AI helps infrastructure and DevOps engineers query operational runbooks and technical documentation in natural language. Instead of relying solely on a model's training data, it retrieves evidence from a local knowledge base and generates structured answers with source references.

Built by Saqib Butt as a hands-on Generative AI Engineering project. The completed local baseline demonstrates how AI application development, infrastructure automation, database engineering, observability and security fit together without requiring a paid AI API or cloud subscription.

## What the system does

- Ingests Markdown and plain-text operational documentation.
- Converts document chunks into embeddings using a local model.
- Stores embeddings, source text and metadata in PostgreSQL with pgvector.
- Retrieves relevant evidence using cosine distance.
- Orchestrates retrieval and generation with LangGraph.
- Validates structured claims, source identifiers and supporting quotations before returning an answer.
- Returns an insufficient-evidence response when context is unavailable or the model abstains; rejects invalid model output.
- Exposes a FastAPI interface with liveness, readiness and request logging.

## Architecture and complete data flow

![KnowledgeOps AI ingestion and question-answering architecture](architecture.svg)

[PNG diagram](architecture.png) | [Editable Graphviz source](architecture.dot) | [Architecture details](docs/architecture.md)

The diagram shows logical operations, not separate containers for each processing step. Both embedding operations and answer generation use the same Ollama service. The ingestion CLI and API run independently; the API reads indexed documents through a restricted database role.

### 1. Document ingestion

The on-demand ingestion service reads `.md` and `.txt` files from `labs/documents/`, splits them into 800-character chunks with 120-character overlap, and uses `nomic-embed-text:v1.5` to generate 768-dimensional embeddings. Text, source path, offsets, chunk index and embedding metadata are stored together. The pipeline prepares all records before transactionally replacing the `infrastructure-lab` collection. Dry-run mode does not write to or connect to PostgreSQL.

### 2. Question answering

A client sends a question to `POST /ask`. FastAPI invokes a LangGraph workflow that embeds the question with the same embedding model, searches pgvector by cosine distance, and prepares a bounded context. The baseline uses top-k 1 and a 3,200-character evidence budget. If usable context exists, Ollama runs `qwen3:4b` to generate structured JSON claims; otherwise the workflow abstains. Python validates source IDs and supporting quotations outside the graph, before publishing the response. This checks citation integrity, not factual entailment. The live API does not enable a calibrated relevance threshold.

## Technology stack

| Component | Purpose |
|---|---|
| Python / FastAPI | HTTP API, integration and validation |
| LangGraph | Conditional retrieval and generation workflow |
| Ollama / Qwen3 4B | Local language model inference |
| Nomic Embed Text v1.5 | Document and query embeddings |
| PostgreSQL 17 / pgvector | Persistent text, metadata and vector similarity search |
| Docker / Docker Compose | Reproducible local service deployment |

## Quick start

Requires Git, Docker with Compose, sufficient memory and disk space, and internet access for initial image/model downloads. CPU inference is supported; a compatible NVIDIA GPU is optional.

```bash
git clone https://github.com/gopher-opsx/knowledgeops-ai.git
cd knowledgeops-ai
cp .env.example .env
```

Set strong, separate `POSTGRES_PASSWORD` and `POSTGRES_READER_PASSWORD` values in `.env`. Never commit credentials.

```bash
kc() {
  docker compose -f compose.yaml -f compose.db.yaml -f compose.app.yaml "$@"
}
kc config --quiet
kc up -d --wait ollama postgres
kc exec ollama ollama pull qwen3:4b
kc exec ollama ollama pull nomic-embed-text:v1.5
kc build api
kc run --rm --no-deps ingest
```

**Required before API startup:** provision the restricted `knowledgeops_reader` role with SELECT access to `public.document_chunks`, following [step 9 of the installation guide](docs/student-setup.md#9-provision-the-restricted-database-reader). Set its password to the configured reader password. Then:

```bash
kc up -d --no-build --wait api
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
curl -fsS --max-time 360 -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which command checks Linux inode usage?"}'
```

Open [Swagger UI](http://localhost:8000/docs). See the [complete installation guide](docs/student-setup.md) for reader provisioning, restart and troubleshooting.

## API and example use cases

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process liveness |
| `GET /ready` | Required models and indexed knowledge availability |
| `POST /ask` | Question (1–2,000 characters); structured answer |
| `GET /docs` | Interactive OpenAPI interface |

Sample questions: Which command checks inode usage? How can I inspect logs from a restarted Kubernetes container? Does a failed readiness probe restart a container? The provided knowledge base contains Kubernetes pod restart and Linux disk usage runbooks. Questions about unknown company policies or VPN addresses should result in insufficient evidence, not invented details.

The response contract includes `status`, `answer`, `claims` and `sources`, with an optional `reason`. `citation_checked` means the answer passed the citation checks; `insufficient_evidence` means the system abstained. Invalid model references are rejected with HTTP 502. A model timeout returns HTTP 504.

## Operational design and security

- API and Ollama host ports are bound to loopback; PostgreSQL has no published host port.
- The API image runs as a non-root user; separate reader and ingestion credentials limit database access.
- Persistent volumes retain models and indexed documents across restarts.
- Ollama cloud features and LangSmith/LangChain tracing are disabled in the supplied configuration.
- Request IDs, duration and status logs support troubleshooting; Docker rotates API logs (10 MB, 3 files).
- Health and readiness are separate. The readiness check verifies the required model names and matching indexed data, not inference accuracy.

## Evaluation and validation

The recorded [lesson 032 baseline](docs/checkpoints/032.md) used local CPU inference, two documents, four chunks and six questions. These are historical checkpoint results, not an independent rerun or a production benchmark.

| Metric | Recorded result |
|---|---:|
| API success | 6/6 |
| Expected response status | 6/6 |
| Expected source retrieval | 4/4 |
| Unsupported-question abstention | 2/2 |
| Fully satisfactory answers (manual review) | 4/6 |
| Mean response latency | 19.02 s |
| Range | 10.00–35.44 s |

The [final acceptance checkpoint](docs/checkpoints/034.md) records stack restart, persistence, restricted database access and isolated database initialization checks. It reused existing images and models; a full cold install on a second machine has not been independently confirmed.

To reproduce the evaluation:

```bash
mkdir -p .evaluation
kc exec -T api python - < labs/lesson_032.py | tee .evaluation/baseline.jsonl
```

Review answers manually; automated contract screening is not a factual accuracy test.

## Repository map

```text
knowledgeops-ai/
├── README.md
├── architecture.svg / architecture.png / architecture.dot
├── compose.yaml          # Ollama
├── compose.db.yaml       # PostgreSQL + pgvector
├── compose.app.yaml      # API and ingestion
├── compose.gpu.yaml      # Optional NVIDIA GPU override
├── compose.dev.yaml      # Python development service
├── db/init/              # Enable vector extension
├── labs/
│   ├── documents/        # Sample runbooks
│   ├── lesson_022.py     # Chunking and embeddings
│   ├── lesson_023.py     # Database storage and retrieval
│   ├── lesson_025.py     # Ingestion CLI
│   ├── lesson_026.py     # Evidence preparation
│   ├── lesson_027.py     # LangGraph workflow
│   ├── lesson_028.py     # Structured generation and validation
│   ├── knowledgeops_api.py
│   ├── lesson_032.py     # Evaluation harness
│   └── Dockerfile
└── docs/                 # Setup, architecture and 36 checkpoints
```

## Limitations and future direction

This is a completed **local educational baseline**, not a production-certified enterprise platform. Single-chunk retrieval can miss evidence; citation checks do not guarantee correctness; the small evaluation dataset cannot establish general accuracy. Prompt injection immunity is not guaranteed, and indirect injection testing remains outstanding. Authentication, tenant isolation, high availability, live infrastructure diagnostics and autonomous remediation are not implemented. Do not expose the API directly to the internet.

Future work could include calibrated retrieval and larger evaluations, incremental indexing, authenticated access, centralized secrets, distributed observability and Kubernetes deployment. MCP and cloud architectures are discussed in course checkpoints, not implemented in this baseline.

## Learning checkpoints

The repository was developed across 36 lesson checkpoints. Where the corresponding Git tags are available, inspect an earlier stage with `git switch --detach lesson-001` and return with `git switch main`. See [final checkpoint](docs/checkpoints/036.md).

## Author

Saqib Butt — Senior DevOps / Cloud Infrastructure Engineer

[GitHub project](https://github.com/gopher-opsx/knowledgeops-ai) · [LinkedIn](https://www.linkedin.com/in/saqibutt-devops/)
