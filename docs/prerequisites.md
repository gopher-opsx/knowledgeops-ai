# KnowledgeOps AI — Development Prerequisites

## Hardware Recommendations

| Resource | Suggested Starting Point | Recommended |
|----------|--------------------------|-------------|
| CPU | 4 cores, 64-bit | 8 cores or more |
| Host RAM | 16 GB | 32 GB or more |
| Free storage | 30 GB | 50 GB or more, SSD preferred |
| GPU | Optional | Compatible GPU |

These are provisional planning recommendations.

Actual requirements depend on model size, context length,
container memory allocation and workload.

CPU-only execution is the mandatory course baseline.
GPU acceleration is optional.

## Required Software

- Windows with WSL 2, or a compatible Linux environment
- Docker Desktop or Docker Engine
- Docker Compose
- Git
- VS Code or another suitable IDE
- Bash or PowerShell terminal
- Web browser

Python and application dependencies will be provided
through Docker containers.

Separate host installations of Ollama, PostgreSQL
and LangGraph are not required.

## Instructor Environment

Recorded: 2026-12-17

| Component | Configuration |
|-----------|---------------|
| Git | 2.55.0.windows.3 |
| WSL | 2.7.11.0 |
| WSL kernel | 6.18.33.2-2 |
| Docker Desktop | 4.103.0 |
| Docker Engine | 29.10.2 |
| Docker Compose | 5.8.1 |
| Container OS | Linux |
| Architecture | x86_64 |
| Docker logical CPUs | 16 |
| Docker available RAM | 15.49 GiB |
| D: drive free space | 356 GB |
| GPU | NVIDIA Quadro T2000 Max-Q |
| GPU VRAM | 4096 MiB |
| NVIDIA driver | 610.60 |
| CUDA driver compatibility | 13.3 |

These versions describe the instructor environment.
They are not mandatory minimum software versions.

## Environment Validation

Run the following commands:

```bash
git --version

docker version

docker compose version

docker info --format 'OS={{.OSType}} Architecture={{.Architecture}} CPUs={{.NCPU}} Memory={{.MemTotal}}'
```

On Windows:

```bash
wsl --version
wsl --list --verbose
```

For optional NVIDIA GPU detection:

```bash
nvidia-smi
```

Verify free space on the drive containing Docker's
images, volumes and virtual disk.

## Internet Requirements

Internet access is required initially to download:

- Application source code
- Docker container images
- Python dependencies
- Language models
- Embedding models

The planned application uses local inference.

No mandatory paid AI APIs or cloud accounts are required.

## Remaining Runtime Validation

- CPU-only inference
- Container GPU access
- Ollama GPU acceleration
- Model download sizes
- Peak memory consumption
- Inference performance
- Complete application resource utilization
- Local inference without external AI APIs

These checks will be performed during the corresponding
practical lessons.
