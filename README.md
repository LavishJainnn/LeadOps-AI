# LeadOps AI — Intelligent Sales & Knowledge Assistant

LeadOps AI is a single-organization internal sales workbench that standardizes inbound enquiries across four channels (**web**, **email**, **WhatsApp**, **CSV**), performs conservative exact-match lead deduplication, extracts structured requirements using Gemini structured outputs, retrieves approved knowledge via **PostgreSQL + pgvector**, drafts grounded replies with source citations, and requires explicit human review before simulated outbound handoff.

> **Portfolio Disclaimer:** All fixtures, policies, contacts, and test datasets (`test datasets/`) are synthetic portfolio data. No live customer integrations, autonomous sending, or production sales claims are included.

---

## Architecture & Tech Stack

```text
Web / Email / WhatsApp / CSV
        │
        ▼
FastAPI Channel Adapters (normalize + validate + SHA-256 hash + exact dedup)
        │
        ▼
PostgreSQL 17 + pgvector (leads, events, documents, chunks, runs, drafts, reviews)
        │  (operator clicks Process)
        ▼
Step 1: Gemini Structured Extraction  ──► Deterministic Qualification (ready / needs_info / out_of_scope)
        │
        ▼
Step 2: pgvector Cosine Retrieval (active docs only, top-K=5, min similarity=0.35)
        │
        ▼
Step 3: Gemini Grounded Draft Reply (validated citation_chunk_ids or explicit abstention)
        │
        ▼
React + Vite Review Queue (approve / edit_approve / reject with optimistic revision lock + audit log)
        │
        ▼
Simulated Outbound Export (approved drafts only; 409 blocked otherwise)
```

| Layer | Technology |
|---|---|
| **Backend API** | Python 3.11, FastAPI, Pydantic v2 |
| **Database & Vector Store** | PostgreSQL 17 + `pgvector` (exact cosine distance `<=>`, 1536 dims) |
| **ORM & Migrations** | SQLAlchemy 2.x (`psycopg` v3 synchronous sessions), Alembic |
| **AI & Embeddings** | `google-genai` SDK (`gemini-3.1-flash-lite` structured JSON, `gemini-embedding-001`) |
| **Document Parsing** | `pypdf` (text PDFs), UTF-8 plain text & Markdown (no OCR) |
| **Frontend** | React 18, TypeScript, Vite, React Router |
| **Testing** | `pytest`, `TestClient`, `vitest`, `@testing-library/react` |

---

## Repository Structure

```text
LeadOps AI/
├── backend/
│   ├── alembic/                 # PostgreSQL + pgvector schema migrations
│   ├── app/
│   │   ├── adapters/            # web, email, whatsapp, csv row, multipart csv import
│   │   ├── ai/                  # GeminiClient, EmbeddingService, LLMService, prompts, qualification
│   │   ├── api/                 # FastAPI routers (/health, /ingest, /imports, /leads, /runs, /documents, /knowledge, /drafts)
│   │   ├── dependencies/        # RBAC actor context (X-User-Role / require_admin) & DI providers
│   │   ├── models/              # SQLAlchemy 2.x models (User, Lead, Event, Document, Chunk, Run, Draft, Review)
│   │   ├── rag/                 # Document loader, 350-token/50-overlap chunker, XML context builder
│   │   ├── repositories/        # Data-access queries & atomic optimistic review updates
│   │   ├── schemas/             # Pydantic v2 input/output & structured LLM contracts
│   │   ├── services/            # Transactional business logic (external AI calls outside DB tx)
│   │   ├── config.py            # pydantic-settings configuration
│   │   ├── db.py                # Engine & request-scoped Session dependency
│   │   ├── exceptions.py        # DomainError -> standard error envelope
│   │   ├── normalization.py     # Email lowercase, E.164 phone, UTC datetime helpers
│   │   └── main.py              # FastAPI app factory & CORS
│   ├── tests/                   # Unit, integration, dataset, fault-injection & security tests
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── alembic.ini
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/                 # Typed REST client & error normalization
│   │   ├── components/          # AppShell, ChannelSimulatorModal, ErrorBanner, StatusBadge
│   │   ├── context/             # Actor role context (admin / reviewer)
│   │   └── pages/               # InboxPage, LeadDetailPage, ReviewPage, KnowledgePage
│   ├── package.json
│   └── vite.config.ts
├── scripts/
│   ├── seed.py                  # Seed RBAC users & knowledge_docs.jsonl
│   ├── replay.py                # Replay channel_cases.jsonl in sequence
│   ├── evaluate.py              # Offline & live dataset evaluation + CSV/Markdown reports
│   └── demo.py                  # Reproducible 6-step end-to-end interview demonstration
├── test datasets/               # Synthetic fixtures (channel, knowledge, extraction, rag, review, failure)
├── compose.yaml                 # PostgreSQL + pgvector & backend API services
├── .env.example
└── README.md
```

---

## Prerequisites & Environment Configuration

1. Copy the environment template and fill in your credentials locally (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
2. Required environment variables (see `.env.example`):
   - `DATABASE_URL` — PostgreSQL connection string (`postgresql+psycopg://postgres:postgres@localhost:5432/leadops_ai`)
   - `GEMINI_API_KEY` — Gemini API key used by `google-genai`
   - `LLM_MODEL` — Structured generation model (default `gemini-3.1-flash-lite`)
   - `EMBEDDING_MODEL` — Embedding model (default `gemini-embedding-001`)
   - `EMBEDDING_DIM` — Vector dimensionality (`1536`)
   - `RETRIEVAL_K` / `SIMILARITY_MIN` — Top-K (`5`) and minimum cosine similarity (`0.35`)
   - `JWT_SECRET`, `API_TIMEOUT_SECONDS` (`45`), `LOG_LEVEL` (`INFO`)

---

## Running with Docker Compose

`compose.yaml` starts `db` (`pgvector/pgvector:pg17`) and `backend` (running `alembic upgrade head` automatically on startup):

```powershell
docker compose up --build
```

- Backend Swagger UI: `http://127.0.0.1:8000/docs`
- Liveness check: `GET http://127.0.0.1:8000/api/v1/health`

Run the React frontend locally alongside Docker Compose:

```powershell
cd frontend
npm install
npm run dev
```

- Frontend Workbench: `http://localhost:5173` (proxies `/api` to `http://127.0.0.1:8000`)

---

## Local Development Setup (Without Docker)

### 1. Database & Backend

Ensure PostgreSQL 17 with the `pgvector` extension is running on `localhost:5432`, then:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Production build & typecheck:

```powershell
cd frontend
npm run typecheck
npm run build
```

---

## Role-Based Access Control (RBAC)

Operational endpoints require a valid `X-User-Role` header (`admin` or `reviewer`, defaulting to `admin` in local workbench mode; invalid roles return `403 INSUFFICIENT_ROLE`):

- **Admin (`admin`)**: Full workbench access, including knowledge document upload (`POST /api/v1/documents`), activation (`POST /api/v1/documents/{id}/activate`), and retirement (`POST /api/v1/documents/{id}/retire`).
- **Reviewer (`reviewer`)**: Can ingest/list leads, process events, query active knowledge, and approve/edit/reject/export drafts (`POST /api/v1/drafts/{id}/review`, `GET /api/v1/drafts/{id}/export`). Attempting document upload/activation/retirement returns `403 INSUFFICIENT_ROLE`.
- **Health (`GET /api/v1/health`)**: Unauthenticated liveness probe returning `{"status": "ok"}`.

---

## Running Tests & Synthetic Evaluation Suites

### Automated Test Suites

```powershell
# Backend tests (unit, API, pgvector, RBAC, fault injection, prompt injection, secret hygiene)
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend tests
cd frontend
npm test
```

### Seed, Replay & Evaluation Scripts

Run from the repository root using `backend\.venv\Scripts\python.exe`:

```powershell
# 1. Seed local RBAC users and synthetic knowledge corpus (KB01-KB09)
.\backend\.venv\Scripts\python.exe -m scripts.seed

# 2. Replay channel_cases.jsonl (I01-I16) against the running server (or --offline)
.\backend\.venv\Scripts\python.exe -m scripts.replay --offline

# 3. Run full offline deterministic evaluation across all synthetic datasets
.\backend\.venv\Scripts\python.exe -m scripts.evaluate --mode offline --output-csv reports/evaluation_results_offline.csv --output-md reports/evaluation_summary_offline.md

# 4. Run live Gemini + pgvector evaluation (uses GEMINI_API_KEY & DATABASE_URL from .env via Settings)
.\backend\.venv\Scripts\python.exe -m scripts.evaluate --mode live --output-csv reports/evaluation_results_live.csv --output-md reports/evaluation_summary_live.md
```

Evaluation outputs follow `test datasets/evaluation_results_template.csv` (`case_id,expected,actual,pass_fail,latency_ms,model,prompt_version,notes`) and report `dev` vs `holdout` splits separately with sample counts.

---

## 5-Minute End-to-End Demonstration

Run the 6-step demonstration script (replaying web + email for one lead, verifying duplicate replay, extracting + retrieving + drafting, verifying pricing abstention, approving/exporting a draft with audit log, and displaying the evaluation summary):

```powershell
# Against running backend + PostgreSQL + Gemini:
.\backend\.venv\Scripts\python.exe -m scripts.demo --base-url http://127.0.0.1:8000 --output reports/demo_transcript.md

# Or self-contained offline mode:
.\backend\.venv\Scripts\python.exe -m scripts.demo --offline --output reports/demo_transcript_offline.md
```
