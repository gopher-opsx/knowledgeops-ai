# KnowledgeOps AI — Application Architecture

## 1. Overview

KnowledgeOps AI is a private infrastructure knowledge
assistant that retrieves information from engineering
documentation and generates answers using local AI models.

## 2. System Architecture

```text
             Engineer / API Client
                       |
                       v
+---------------------------------------------+
|           Docker Compose Environment        |
|                                             |
|              FastAPI                        |
|                 |                           |
|          Python Application                 |
|                 |                           |
|          LangGraph Workflow                 |
|                 |                           |
|        +--------+--------+                  |
|        |                 |                  |
|        v                 v                  |
|     Ollama           PostgreSQL             |
|                      + pgvector            |
|        |                 |                  |
|   Model Storage     Database Storage        |
+---------------------------------------------+
```

## 3. Component Responsibilities

| Component | Responsibility |
|-----------|----------------|
| FastAPI | HTTP application interface |
| Python | Application logic and service integration |
| LangGraph | RAG workflow orchestration |
| Ollama | Local language and embedding model serving |
| PostgreSQL | Persistent document and metadata storage |
| pgvector | Vector storage and similarity search |
| Docker Compose | Local service deployment |

## 4. Document Ingestion

```text
Infrastructure Documentation
             |
             v
       Text Extraction
             |
             v
        Text Chunking
             |
             v
    Ollama Embedding Model
             |
             v
     PostgreSQL + pgvector
```

The ingestion workflow prepares documents for semantic
search independently of user requests.

Each stored chunk contains its text, embedding and
source metadata.

## 5. Question-Answering Workflow

```text
       Infrastructure Question
                  |
                  v
               FastAPI
                  |
                  v
          LangGraph Workflow
                  |
                  v
          Question Embedding
                  |
                  v
       PostgreSQL Vector Search
                  |
                  v
          Retrieved Context
                  |
        Is context usable?
           /            \
         Yes             No
          |               |
          v               v
    Ollama LLM      Insufficient
          |           Evidence
          v               |
    Answer Generation     |
          |               |
          +-------+-------+
                  |
                  v
          Application Response
```

Document and query embeddings must use compatible
embedding configurations.

Retrieved context is used to generate answers with
source references. Citation validation alone does
not guarantee factual correctness.

## 6. Deployment Principles

- Local inference through Ollama.
- Internal Docker service communication.
- Persistent model and database storage.
- Restricted host network exposure.
- No mandatory paid cloud services.
- Independent ingestion and question-answering workflows.

## 7. Application Scope

Included:

- Document ingestion
- Semantic search
- Local model inference
- Retrieval-augmented generation
- LangGraph orchestration
- Source reference validation
- Operational monitoring
- Evaluation and security

Excluded:

- AI model training
- Autonomous infrastructure remediation
- Live Kubernetes diagnostics
- MCP server implementation
- Enterprise high-availability deployment

## 8. Architecture Status

This document defines the intended architecture.

Implementation, integration, testing and operational
verification will be performed progressively throughout
the remaining practical lessons.

The final architecture must be reconciled with the
validated application before course recording.
