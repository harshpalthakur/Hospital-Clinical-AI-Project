# Hospital Clinical AI

Private, on-prem clinical AI assistant built with FastAPI, Ollama, and local retrieval-augmented generation (RAG).

This project includes:

- Authenticated chat over a local Ollama model
- PDF and TXT ingestion for document-grounded Q&A
- Role-based access for hospital users
- Admin tools for users, audit logs, and RAG evaluation
- A browser UI, CLI, Docker workflow, and tests

### Architecture

```text
Browser UI / CLI
        |
        v
FastAPI (port 8000)
        |
        +--> Auth + audit + admin routes
        +--> Chat routes
        +--> RAG routes
        |
        v
Ollama (port 11434)
        |
        v
Local model (phi3, mistral, llama3.x, etc.)
```

### Quick Start

1. Install Ollama from [ollama.com](https://ollama.com/download).
2. Pull a model:

```bash
ollama pull phi3:latest
```

3. Create and activate a virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Copy the example environment file:

```bash
# Windows
copy .env.example .env

# Linux / macOS
cp .env.example .env
```

6. Start the API:

```bash
uvicorn app.main:app --reload --port 8000
```

7. Open:

- App: [http://localhost:8000](http://localhost:8000)
- Docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### Important Environment Variables

```env
OLLAMA_URL=http://localhost:11434
MODEL_NAME=phi3:latest
SECRET_KEY=change-this-to-a-long-random-secret
SEED_DEMO_USERS=true
```

Bootstrap behavior:

- `SEED_DEMO_USERS=true` seeds first-run demo users
- `BOOTSTRAP_ADMIN_USERNAME` and `BOOTSTRAP_ADMIN_PASSWORD` create a custom first admin instead

### Demo Users

If demo seeding is enabled on an empty database, the app creates:

- `admin / admin123`
- `doctor1 / doctor123`
- `nurse1 / nurse123`

Change these immediately outside demo use.

### Main Routes

Public:

- `GET /api/health`

Authenticated:

- `POST /api/auth/login`
- `GET /api/auth/me`
- `PUT /api/auth/change-password`
- `POST /api/chat`
- `POST /api/chat/stream`
- `GET /api/models`
- `POST /api/rag/ingest`
- `POST /api/rag/ingest/file`
- `POST /api/rag/ingest/pdf`
- `POST /api/rag/ask`
- `POST /api/rag/stream`
- `GET /api/rag/status`

Admin only:

- `GET /api/auth/users`
- `POST /api/auth/users`
- `PUT /api/auth/users/{username}/activate`
- `PUT /api/auth/users/{username}/deactivate`
- `GET /api/auth/audit`
- `GET /api/auth/stats`
- `GET /api/logs`
- `POST /api/rag/evaluate`
- `DELETE /api/rag/source/{source_name}`
- `DELETE /api/rag/clear`

### CLI

Authenticated API mode:

```bash
python scripts/cli.py --username admin --password admin123
```

Direct Ollama mode:

```bash
python scripts/cli.py --direct
```

You can also authenticate with `--token`, `HOSPITAL_AI_USERNAME`, and `HOSPITAL_AI_PASSWORD`.

### Docker

```bash
docker compose up --build
docker exec hospital-ollama ollama pull phi3:latest
```

The Docker image installs the full dependency set used by the app, including the semantic-search stack.

### Testing

```bash
pytest -q
```

GitHub Actions CI is included at `.github/workflows/ci.yml`.

### Project Layout

```text
app/
  auth/          JWT auth helpers
  db/            SQLite persistence and audit logging
  middleware/    Request logging
  rag/           Retrieval store and evaluation helpers
  routers/       FastAPI route modules
  config.py      Environment-driven settings
  llm_client.py  Ollama client wrapper
  main.py        FastAPI entry point
frontend/
  index.html     Browser UI
scripts/
  cli.py         Terminal chat client
  benchmark.py   Ollama benchmark helper
  evaluate_rag.py
  quantize.py
tests/
  test_api.py
  test_rag_store.py
```

### Security Notes

Before using this outside a demo environment:

- Set a strong `SECRET_KEY`
- Disable demo users or replace them with bootstrap admin credentials
- Review CORS settings
- Keep `.env`, `hospital_llm.db`, `hospital_llm.db-wal`, and `hospital_llm.db-shm` out of Git
- Review audit-log access and retention policies

### Publish Checklist

Before pushing this repo to GitHub:

1. Confirm `.env` is not committed.
2. Remove any local database snapshot from Git tracking.
3. Remove local model artifacts from `models/`.
4. Verify `.env.example` matches the configuration you want to share.

<!-- Legacy README preserved below during rewrite.
# Local LLM Deployment on Edge Hardware

> **Private AI. No cloud. No API keys. No cost.**
> Run powerful language models locally using Ollama, llama.cpp, and GGUF quantization.

---

## What this project does

This is a complete backend + frontend system that lets you run LLMs (Mistral, Phi-3, LLaMA) entirely on your own machine or edge device. It solves the real enterprise problem of running AI where data privacy regulations prevent sending data to cloud APIs (HIPAA, GDPR, classified environments).

```
User â Chat UI â FastAPI (port 8000) â Ollama (port 11434) â GGUF Model
```

---

## Quick Start

### 1. Install Ollama
```bash
# Linux / macOS
curl -fsSL https://ollama.ai/install.sh | sh

# Windows: download from https://ollama.ai/download
```

### 2. Pull a free model
```bash
ollama pull mistral          # 4 GB â best default
# or
ollama pull phi3             # 2 GB â fastest, good for weak hardware
```

### 3. Clone and run this project
```bash
git clone <your-repo>
cd local-llm-edge

python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

### 4. Open the chat UI
```
http://localhost:8000
```

API docs (auto-generated by FastAPI):
```
http://localhost:8000/docs
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Liveness check â is Ollama reachable? |
| `POST` | `/api/chat` | Send a message, get full response |
| `POST` | `/api/chat/stream` | Streaming response (Server-Sent Events) |
| `GET` | `/api/models` | List all pulled Ollama models |

### Example: call the API directly
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is GGUF quantization?", "system": "Be concise."}'
```

---

## Docker (deploy to any edge device)

```bash
# Start everything (Ollama + FastAPI) with one command
docker compose up

# Pull a model into the running Ollama container
docker exec ollama ollama pull mistral
```

---

## Project Structure

```
local-llm-edge/
âââ app/
â   âââ main.py          # FastAPI app + startup
â   âââ config.py        # Settings from .env
â   âââ llm_client.py    # Ollama API wrapper (generate, stream, list)
â   âââ models.py        # Pydantic schemas
â   âââ routers/
â       âââ chat.py      # /chat and /chat/stream endpoints
â       âââ health.py    # /health endpoint
âââ frontend/
â   âââ index.html       # Chat UI (streaming, dark theme)
âââ models/
â   âââ README.md        # How to download GGUF files
âââ .env                 # Configuration
âââ Dockerfile
âââ docker-compose.yml
âââ requirements.txt
```

---

## Configuration (.env)

```env
OLLAMA_URL=http://localhost:11434
MODEL_NAME=mistral
MAX_TOKENS=512
TEMPERATURE=0.7
```

Change `MODEL_NAME` to any model you've pulled: `phi3`, `llama3.2`, `codellama`, etc.

---

## Where this is used in the real world

| Industry | Use case |
|---|---|
| Healthcare | Patient data stays on-premise â HIPAA compliant AI |
| Defense | Air-gapped deployments, classified operations |
| Manufacturing | AI assistants on factory floor machines (offline) |
| Banking | Document summarization without PII leaving the building |
| Retail | Smart kiosks with AI, no internet dependency |
| Education | One local server for an entire school, zero per-student cost |

---

## Quantization cheatsheet

| Format | Bits | RAM (7B model) | Use |
|---|---|---|---|
| Q2_K | 2 | ~2.5 GB | Raspberry Pi |
| Q4_K_M | 4 | ~4.1 GB | Best default â |
| Q5_K_M | 5 | ~5.0 GB | Near-lossless |
| Q8_0 | 8 | ~7.5 GB | Max quality |

---

## Tech Stack (all free, all open source)

- **Ollama** â model management + local inference server
- **llama.cpp** â C++ inference engine (powers Ollama)
- **GGUF** â compressed model format for edge deployment
- **FastAPI** â async Python web framework
- **Pydantic** â request/response validation
- **Uvicorn** â ASGI server
- **Docker** â container deployment

No paid APIs. No accounts required. No data leaves your machine.
-->
