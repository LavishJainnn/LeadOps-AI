# LeadOps AI — Technical Architecture & Codebase Guide

> **Scope & Grounding:** Every file path, symbol name, schema field, configuration default, and evaluation metric in this document is derived directly from the repository source code and checked-in report artifacts. All synthetic fixtures in `test datasets/` are fictional portfolio data; outbound delivery is intentionally simulated.

---

## 1. Executive Overview

**LeadOps AI** is a single-organization internal sales workbench and grounded knowledge assistant. Its core engineering goal is to bridge messy multi-channel lead intake with LLM-powered qualification and reply drafting **without** sacrificing data integrity, factual grounding, or human oversight.

### Core Architectural Invariants
1. **Idempotent, Conservative Ingestion:** Inbound enquiries from Web, Email, WhatsApp, and CSV are normalized to one canonical contract (`NormalizedEvent`), deduplicated idempotently by `(channel, external_id)` + SHA-256 `payload_hash`, and linked to `Lead` records strictly via exact normalized email or E.164 phone (never fuzzy matching). Ambiguous cross-lead matches are quarantined as `identity_conflict=true` (`lead_id=NULL`).
2. **Short Database Transactions Around External AI I/O:** Long-running external calls (Gemini LLM generation and embedding APIs) are **never** executed inside an open database write transaction. The processing pipeline splits into `Transaction 1 (create running Run)` $\rightarrow$ `External AI/RAG Stage` $\rightarrow$ `Transaction 2 (persist extraction, supersede old pending drafts, insert Draft, update Lead)`.
3. **Strict Knowledge Grounding & Abstention:** Only documents in the `active` lifecycle state are searchable via `pgvector` cosine distance. LLM outputs for Q&A and reply drafting must cite exact `chunk_id` values present in the retrieved XML context (`<source_chunks>`), or explicitly abstain (`"I do not have approved information on this."`).
4. **Prompt-Injection & PII Boundaries:** Untrusted user messages and retrieved chunks are wrapped in XML delimiters (`<lead_message>`, `<question>`, `<source_chunks>`) with system instructions prohibiting instruction execution. Contact PII (`name`, `email`, `phone`, `company`) is excluded from LLM prompts, and `raw_payload` / API secrets are excluded from API summaries and logs.
5. **Human-in-the-Loop Gate & Optimistic Concurrency:** AI drafts enter a `pending` queue (`revision=1`). Reviewing (`approve`, `edit_approve`, `reject`) uses `SELECT ... FOR UPDATE` plus an atomic conditional `UPDATE ... WHERE status='pending' AND revision=:expected_revision` to prevent stale-read overwrites (`409 STALE_DRAFT_REVISION`). Exporting an unapproved draft is blocked (`409 DRAFT_NOT_APPROVED`), and approved exports return `handoff_mode="simulated"`.

### High-Level System Architecture

```mermaid
flowchart TB
    subgraph Client["Frontend Workbench (React 18 + Vite)"]
        UI_Inbox["InboxPage (/) + ChannelSimulatorModal"]
        UI_Lead["LeadDetailPage (/leads/:leadId)"]
        UI_Review["ReviewPage (/review)"]
        UI_KB["KnowledgePage (/knowledge)"]
        UI_Client["api/client.ts (X-User-Role header + ApiError)"]
    end

    subgraph API["FastAPI Layer (backend/app/api/)"]
        R_Ingest["/ingest/{channel} & /imports/csv"]
        R_Leads["/leads & /events"]
        R_Runs["/events/{id}/extract, /process & /runs/{id}"]
        R_Docs["/documents & /knowledge/ask"]
        R_Drafts["/drafts & /drafts/{id}/review, /export"]
    end

    subgraph Core["Service & Domain Layer"]
        S_Ingest["IngestionService + Channel Adapters"]
        S_Lead["LeadService"]
        S_Extract["ExtractionService"]
        S_Proc["ProcessingService"]
        S_Doc["DocumentService + Loader/Chunker"]
        S_Know["KnowledgeService + Context Builder"]
        S_Rev["ReviewService"]
    end

    subgraph AI["AI & Guardrail Layer (backend/app/ai/)"]
        LLM["LLMService (retries, JSON parse, Pydantic & citation checks)"]
        Emb["EmbeddingService (batched, retries)"]
        Qual["compute_qualification (deterministic)"]
        Gemini["google-genai SDK (GeminiClient / GeminiEmbeddingClient)"]
    end

    subgraph DB["PostgreSQL 17 + pgvector"]
        T_Leads["leads, events, users"]
        T_Docs["documents, chunks (Vector 1536)"]
        T_Runs["runs, drafts, reviews"]
    end

    UI_Inbox --> UI_Client
    UI_Lead --> UI_Client
    UI_Review --> UI_Client
    UI_KB --> UI_Client
    UI_Client -->|"/api/v1/* (Vite proxy -> :8000)"| API

    R_Ingest --> S_Ingest --> T_Leads
    R_Leads --> S_Lead --> T_Leads
    R_Docs --> S_Doc --> Emb
    S_Doc --> T_Docs
    R_Docs --> S_Know --> Emb
    S_Know --> LLM
    S_Know --> T_Docs
    R_Runs --> S_Extract --> LLM
    R_Runs --> S_Proc
    S_Proc --> S_Extract
    S_Proc --> S_Know
    S_Proc --> LLM
    S_Proc --> T_Runs
    R_Drafts --> S_Rev --> T_Runs

    LLM --> Qual
    LLM --> Gemini
    Emb --> Gemini
```

---

## 2. Technology Stack & Engineering Rationale

| Layer | Technology (Pinned in Repo) | Where Used | Why Chosen & What It Brings |
|---|---|---|---|
| **Backend Web Framework** | **Python 3.11**, **FastAPI** (`>=0.115.0,<1.0.0`), **Uvicorn** (`>=0.32.0`) | `backend/app/main.py`, `backend/app/api/*.py`, `backend/Dockerfile` | High-throughput request routing with automatic OpenAPI/Swagger (`/docs`), clean dependency injection (`Depends`) for DB sessions, RBAC actors, and test doubles, plus Pydantic v2 native serialization. |
| **Validation & Settings** | **Pydantic v2** (`>=2.9.0`), **pydantic-settings** (`>=2.6.0`), **email-validator** (`>=2.2.0`) | `backend/app/schemas/*.py`, `backend/app/config.py` | Enforces strict boundary contracts (`extra="forbid"`), pre-validation normalization (trimming, lowercasing, E.164 phone regex, UTC timezone conversion), and structured error reporting. Also doubles as Gemini's `response_schema`. |
| **Database & Vector Store** | **PostgreSQL 17** + **`pgvector`** (`pgvector/pgvector:pg17`, `pgvector>=0.3.6`) | `compose.yaml`, `backend/alembic/versions/0001_initial_schema.py`, `backend/app/repositories/document_repository.py` | Consolidates relational ACID transactions (leads, optimistic draft locks, audit logs) and semantic vector search (1536-dim cosine distance `<=>`) in a single database. Eliminates cross-system sync drift between document state (`active` vs `retired`) and vector chunks. |
| **ORM & Migrations** | **SQLAlchemy 2.x** (`>=2.0.35`), **psycopg v3** (`>=3.2.0`), **Alembic** (`>=1.14.0`) | `backend/app/db.py`, `backend/app/models/*.py`, `backend/alembic/` | Synchronous `Session` per request (`pool_pre_ping=True`, `expire_on_commit=False`) avoids asyncpg/ORM lazy-loading pitfalls while giving explicit `commit()`/`rollback()` control over short transactions. `JSON().with_variant(JSONB(), "postgresql")` allows fast SQLite unit/eval runs alongside Postgres `JSONB`. |
| **AI & Embeddings** | **`google-genai`** SDK (`>=1.0.0,<2.0.0`), `gemini-3.1-flash-lite` (default config), `gemini-embedding-001` | `backend/app/ai/client.py`, `embeddings.py`, `llm_service.py` | Official unified Gemini SDK supporting schema-constrained JSON output (`response_mime_type="application/json"`, `response_schema=...`, `temperature=0.0`) and task-typed embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, `output_dimensionality=1536`). |
| **Document Parsing** | **`pypdf`** (`>=5.0.0,<8.0.0`), **`python-multipart`** (`>=0.0.12`) | `backend/app/rag/loader.py`, `backend/app/api/documents.py`, `imports.py` | Lightweight pure-Python text extraction from `.pdf` (per-page, explicitly rejecting image-only PDFs without OCR), `.txt`, and `.md` files, plus multipart form/file uploads for documents and CSV batches. |
| **Frontend Workbench** | **React 18.3**, **TypeScript 5.6**, **Vite 6.0**, **React Router 6.28**, **Lucide React 0.468** | `frontend/package.json`, `frontend/src/**` | Zero-bloat, strictly typed SPA (`strict: true`, `noUnusedLocals`, `noUnusedParameters`) with custom CSS design tokens (`tokens.css`) instead of heavy UI frameworks, and a Vite dev proxy forwarding `/api` to `:8000`. |
| **Containerization** | **Docker** & **Docker Compose** | `compose.yaml`, `backend/Dockerfile` | Reproducible `db` (`pgvector/pgvector:pg17` with `pg_isready` healthcheck) and `backend` (auto-runs `alembic upgrade head` on boot) stack. |
| **Testing & Evaluation** | **`pytest`** (`>=8.3.0`), **`httpx`** (`>=0.27.0`), **Vitest 2.1**, **Testing Library**, **jsdom** | `backend/tests/*.py`, `frontend/src/**/*.test.*`, `scripts/evaluate.py` | Covers PostgreSQL/pgvector integration tests (rolled-back savepoint isolation per test), SQLite-backed fault/RBAC/security tests, frontend component/client unit tests, and an automated 72-case synthetic evaluation suite (`offline` and `live`). |

> **Note on Configured Model:** `backend/app/config.py`, `.env.example`, and `compose.yaml` default `LLM_MODEL` to `gemini-3.1-flash-lite` (`API_TIMEOUT_SECONDS=45`) and `EMBEDDING_MODEL` to `gemini-embedding-001`, matching the live evaluation and demo runs in `reports/evaluation_summary_live.md` and `reports/demo_transcript.md`.

---

## 3. Repository & Layered Module Architecture

The backend follows a strict 5-layer separation of concerns inside `backend/app/`:

1. **API Layer (`backend/app/api/` & `main.py`):**
   - Registers 8 routers under `/api/v1`: `health`, `ingest`, `imports`, `leads`, `runs`, `documents`, `knowledge`, `drafts`.
   - Configures CORS (`http://localhost:5173`, `http://127.0.0.1:5173`) and maps `DomainError` exceptions globally to `{"detail": {"code": ..., "message": ...}}`.
   - Resolves request dependencies (`get_db`, `get_current_actor`, `require_admin`, plus overridable service/repo providers in `dependencies/rag.py` and `api/runs.py`).
2. **Adapters Layer (`backend/app/adapters/`):**
   - Implements the `ChannelAdapter` Protocol (`web.py`, `email.py`, `whatsapp.py`, `csv_row.py`) and `CsvImportAdapter` (`csv_import.py`), dispatched via `ChannelNormalizationService` (`__init__.py`).
3. **Service Layer (`backend/app/services/`):**
   - Owns business rules and explicit `db.commit()` / `db.rollback()` transaction boundaries: `IngestionService`, `LeadService`, `DocumentService`, `KnowledgeService`, `ExtractionService`, `ProcessingService`, `ReviewService`.
4. **Repository Layer (`backend/app/repositories/`):**
   - Encapsulates SQLAlchemy queries, pagination, filtering, `pgvector` distance queries, `SELECT ... FOR UPDATE`, and atomic updates (`DocumentRepository`, `DraftRepository`, `EventRepository`, `LeadRepository`, `RunRepository`).
5. **Models, Schemas, RAG & AI (`models/`, `schemas/`, `rag/`, `ai/`):**
   - `models/`: SQLAlchemy 2.x ORM classes mapped to PostgreSQL tables.
   - `schemas/`: Separate Pydantic models for incoming payloads, API responses, and Gemini `response_schema` contracts.
   - `rag/`: Pure-Python `loader.py`, `chunker.py`, and `context.py` (XML context builder).
   - `ai/`: `client.py` (SDK wrapper + error taxonomy), `embeddings.py`, `llm_service.py`, `prompts.py`, `qualification.py`.

---

## 4. Database Schema & Data Modeling

Defined in `backend/alembic/versions/0001_initial_schema.py` and `backend/app/models/*.py`:

```mermaid
erDiagram
    users {
        uuid id PK
        string email UK
        string password_hash
        string role "CHECK ('reviewer','admin')"
        timestamptz created_at
    }
    leads {
        uuid id PK
        string name
        string email UK "nullable, normalized lowercase"
        string phone UK "nullable, E.164"
        string company
        string status "CHECK ('new','review','approved','rejected')"
        timestamptz created_at
        timestamptz updated_at
    }
    events {
        uuid id PK
        uuid lead_id FK "ON DELETE SET NULL"
        string channel "CHECK ('web','email','whatsapp','csv')"
        string external_id
        timestamptz occurred_at
        text message
        string subject
        jsonb raw_payload
        string payload_hash "SHA-256 hex (64 chars)"
        boolean identity_conflict "default false"
        timestamptz created_at
    }
    documents {
        uuid id PK
        string fixture_key UK "nullable"
        string title
        string source
        int version "UQ(source, version)"
        string content_hash "SHA-256 hex"
        string state "CHECK ('pending','active','retired')"
        uuid created_by FK
        timestamptz created_at
    }
    chunks {
        uuid id PK
        uuid document_id FK "ON DELETE CASCADE"
        int ordinal "UQ(document_id, ordinal)"
        text text
        vector embedding "Vector(1536)"
        int page_number "nullable"
        int token_count
    }
    runs {
        uuid id PK
        uuid event_id FK "ON DELETE CASCADE"
        string state "CHECK ('running','succeeded','failed')"
        jsonb extraction "nullable StoredLeadExtraction"
        string model
        string prompt_version
        string error_code "nullable"
        int latency_ms "nullable"
        timestamptz created_at
        timestamptz finished_at "nullable"
    }
    drafts {
        uuid id PK
        uuid run_id FK UK "ON DELETE CASCADE"
        uuid lead_id FK "ON DELETE CASCADE"
        text body
        jsonb citation_chunk_ids
        string status "CHECK ('pending','approved','rejected','superseded')"
        int revision "default 1"
        timestamptz created_at
    }
    reviews {
        uuid id PK
        uuid draft_id FK "ON DELETE CASCADE"
        uuid reviewer_id FK
        string decision "CHECK ('approve','edit_approve','reject')"
        text original_body
        text final_body "nullable"
        text reason "nullable"
        timestamptz created_at
    }

    leads ||--o{ events : "has"
    leads ||--o{ drafts : "has"
    users ||--o{ documents : "creates"
    users ||--o{ reviews : "performs"
    documents ||--o{ chunks : "contains"
    events ||--o{ runs : "triggers"
    runs ||--o| drafts : "produces"
    drafts ||--o{ reviews : "audited_by"
```

### Notable Database Engineering Details
- **Idempotency Constraint:** `uq_events_channel_external_id` on `(channel, external_id)` prevents duplicate event ingestion at the database level, even under concurrent requests.
- **Single Active Run Lock:** `uq_runs_event_id_running` is a **partial unique index** (`WHERE state = 'running'`) on `runs(event_id)`. Two concurrent `POST /events/{id}/process` calls cannot both run AI extraction for the same event; the loser hits `IntegrityError` and receives `409 RUN_ALREADY_RUNNING`.
- **Versioning & Auditability:** `documents` enforces `UNIQUE(source, version)` and links `chunks` via `ON DELETE CASCADE`. Retired documents remain in the database so `DocumentRepository.get_chunks_with_documents_by_ids` can still hydrate historical citations on old `drafts` without polluting active vector search.
- **Immutable Audit Trail:** `reviews` records `original_body`, `final_body`, `reason`, `decision`, and `reviewer_id` on every decision, separate from the mutable `drafts` row.

---

## 5. Detailed Feature Walkthroughs & Data Flows

### Feature 1: Multi-Channel Ingestion, Normalization & Conservative Deduplication

**What it brings:** Allows sales enquiries from heterogeneous sources (web forms, emails, WhatsApp messages, individual CSV rows, or bulk CSV files) to enter one unified pipeline without creating duplicate leads or silently merging distinct people.

**Files:** `backend/app/adapters/*.py`, `backend/app/normalization.py`, `backend/app/schemas/ingest.py`, `backend/app/services/ingestion_service.py`, `backend/app/api/ingest.py`, `backend/app/api/imports.py`.

#### How It Works
1. **Channel Dispatch (`ChannelNormalizationService`):**
   - `POST /api/v1/ingest/web` validates `WebIngestPayload` (`extra="forbid"`) first, then delegates to `WebFormAdapter`.
   - `POST /api/v1/ingest/{channel}` dispatches `"web"`, `"email"`, `"whatsapp"`, or `"csv"` raw dicts to the matching adapter:
     - `WebFormAdapter`: maps `submission_id` $\rightarrow$ `external_id`, `submitted_at` $\rightarrow$ `occurred_at`.
     - `EmailAdapter`: validates `EmailIngestPayload` (ensuring `body.strip()` is non-empty **before** combining), cleans `subject`, and builds `message = f"{subject}\n\n{body}"` if subject is present.
     - `WhatsAppAdapter`: maps `message_id` $\rightarrow$ `external_id`, `sender_phone` $\rightarrow$ `phone`, `profile_name` $\rightarrow$ `name`, `text` $\rightarrow$ `message`.
     - `CsvRowAdapter`: maps `row_id` $\rightarrow$ `external_id`, `enquiry` $\rightarrow$ `message`, `created_at` $\rightarrow$ `occurred_at`.
2. **Canonical Normalization (`NormalizedEvent` + `app/normalization.py`):**
   - `external_id` and `message` are whitespace-trimmed (`clean_required_str`).
   - `name`, `company`, `subject` are trimmed and empty strings converted to `None` (`clean_optional_str`).
   - `email` is trimmed, lowercased, and validated as `EmailStr` (`normalize_email_str`).
   - `phone` strips spaces, hyphens, and parentheses after a leading `+` and validates against `^\+[1-9]\d{7,14}$` (`normalize_e164_phone`).
   - `occurred_at` requires an ISO-8601 datetime with both date/time and explicit timezone (`Z` or offset), converted to UTC (`normalize_utc_datetime`).
   - `compute_payload_hash()` serializes `canonical_payload_dict()` with `sort_keys=True` and computes a 64-char SHA-256 hex digest.
3. **Idempotency & Conservative Dedup (`IngestionService.ingest`):**
   - Checks `EventRepository.get_by_channel_external_id(db, channel, external_id)`.
   - If found: matching `payload_hash` returns `200 OK` with `duplicate=True`; differing `payload_hash` raises `409 EVENT_PAYLOAD_CONFLICT`.
   - If new, `_resolve_or_create_lead` queries `LeadRepository.get_by_email` and `LeadRepository.get_by_phone`:
     - **Both match different leads (`lead_by_email.id != lead_by_phone.id`):** Sets `identity_conflict=True` and `lead_id=None`. The event is stored unlinked and blocked from AI processing (`409 IDENTITY_CONFLICT`).
     - **One or both match the same lead:** Backfills only `NULL` fields (`name`, `company`, `email`, `phone`) via `_backfill_missing_fields` without overwriting existing values. If the matched lead's status was `approved` or `rejected`, it reopens to `review`.
     - **No match:** Creates a new `Lead(status="new")` (even if both `email` and `phone` are `None`, setting `missing_contact=True` in the response).
   - Retries up to `MAX_CONFLICT_RETRIES = 3` on SQL `IntegrityError` to safely handle simultaneous identical deliveries.
4. **Bulk Multipart CSV Import (`POST /api/v1/imports/csv`):**
   - `CsvImportAdapter.parse_bytes` enforces `.csv` extension, allowed content types, non-empty UTF-8-sig decoding, max 5 MB (`max_csv_bytes`), max 1000 rows (`max_csv_rows`), required columns (`row_id`, `enquiry`, `created_at`), and no unexpected/duplicate headers.
   - `IngestionService.import_csv` processes each row independently through `self.ingest(..., channel="csv")`, catching `DomainError` and `ValidationError` per row so one malformed row produces `outcome="error"` / `"conflict"` in `CsvImportResponse` without aborting valid rows.

```mermaid
flowchart TD
    A["Inbound Payload: web / email / whatsapp / csv"] --> B["ChannelAdapter.normalize -> NormalizedEvent"]
    B --> C["Normalize email lowercase, E.164 phone, UTC timestamp + SHA-256 payload_hash"]
    C --> D{"Event exists for (channel, external_id)?"}
    D -- Yes --> E{"payload_hash matches?"}
    E -- Yes --> F["Return 200 OK (duplicate=true)"]
    E -- No --> G["Raise 409 EVENT_PAYLOAD_CONFLICT"]
    D -- No --> H["Lookup Lead by exact email & exact phone"]
    H --> I{"Both match DIFFERENT leads?"}
    I -- Yes --> J["Create Event (lead_id=NULL, identity_conflict=true)"]
    I -- No --> K{"Matched existing lead?"}
    K -- Yes --> L["Backfill NULL fields; reopen approved/rejected -> review"]
    K -- No --> M["Create new Lead (status=new)"]
    L --> N["Create Event (identity_conflict=false) -> Commit"]
    M --> N
    J --> O["Return 201 Created"]
    N --> O
```

---

### Feature 2: Knowledge Base Management, Document Processing & Vector Indexing

**What it brings:** Gives admins a controlled, versioned repository of company policies/service docs where only explicitly approved (`active`) versions influence RAG and AI sales replies.

**Files:** `backend/app/rag/loader.py`, `backend/app/rag/chunker.py`, `backend/app/ai/embeddings.py`, `backend/app/services/document_service.py`, `backend/app/repositories/document_repository.py`, `backend/app/api/documents.py`.

#### How It Works
1. **Upload & Validation (`DocumentService.upload_document` via `POST /api/v1/documents`):**
   - Protected by `require_admin` (`403 INSUFFICIENT_ROLE` for `reviewer`).
   - `load_document_bytes` validates filename, extension (`.pdf`, `.txt`, `.md`, `.markdown`), MIME type, size ($\le$ `5 MB`), and UTF-8 decoding (for text/Markdown). For `.pdf`, `pypdf.PdfReader` extracts text page-by-page; if all pages yield empty text, it raises `422 EMPTY_OR_IMAGE_ONLY_PDF` (no OCR).
   - `normalize_document_text` normalizes line endings, collapses inline spaces/tabs, and collapses 3+ newlines to `\n\n`, then computes SHA-256 `content_hash`.
2. **Token-Window Chunking (`chunk_pages` in `rag/chunker.py`):**
   - Splits each page into whitespace-terminated segments (`_SEGMENT_RE = r"\S+\s*"`) and counts tokens deterministically via `_TOKEN_RE = r"\w+|[^\w\s]"`.
   - Accumulates segments up to `chunk_target_tokens = 350`, emits a `TextChunk` with sequential `ordinal` and `page_number`, then steps backward from `end` up to `chunk_overlap_tokens = 50` to form overlapping context windows (with a forward-progress guard if a single segment exceeds `target_tokens`).
3. **Out-of-Transaction Embedding (`EmbeddingService.embed_documents`):**
   - Batches chunks (`embedding_batch_size = 32`) using `GeminiEmbeddingClient.embed_texts` with `task_type="RETRIEVAL_DOCUMENT"`, `title=clean_title`, and `output_dimensionality=1536`.
   - Verifies both returned embedding count and exact vector length (`1536`), raising `EMBEDDING_COUNT_MISMATCH` or `EMBEDDING_DIMENSION_MISMATCH` on mismatch.
   - Retries `LLMTransientError` up to `llm_max_retries = 2` times using exponential backoff (`base_delay * 2^(attempt-1)`) plus random jitter.
4. **Versioned Persistence & Lifecycle Transitions:**
   - Assigns `version = max(version for source) + 1` and stores the `Document` with `state="pending"` and all `Chunk` rows in a single DB commit.
   - `POST /api/v1/documents/{id}/activate` (admin-only): only transitions `pending` $\rightarrow$ `active`, atomically retiring (`state="retired"`) any previously `active` version sharing the same `source`.
   - `POST /api/v1/documents/{id}/retire` (admin-only): transitions `pending` or `active` $\rightarrow$ `retired` (409 if already retired).

```mermaid
flowchart LR
    U["Admin uploads .pdf / .txt / .md"] --> L["load_document_bytes (normalize + SHA-256; reject image-only PDF)"]
    L --> C["chunk_pages (350 tokens, 50 overlap, keep page_number)"]
    C --> E["EmbeddingService (batches of 32 -> Gemini 1536-dim vectors, outside DB tx)"]
    E --> DB["Insert Document (state=pending, version=next) + Chunks"]
    DB -->|Admin POST /activate| ACT["Retire prior active docs for source -> Set state=active"]
    ACT -->|Admin POST /retire| RET["Set state=retired (kept for historical draft citations)"]
```

---

### Feature 3: Grounded Knowledge Q&A (`/api/v1/knowledge/ask`)

**What it brings:** Enables sales staff to ask ad-hoc policy or service questions and receive answers backed by verifiable chunk excerpts—or an explicit abstention when approved docs do not cover the question (e.g., exact pricing or SLA guarantees).

**Files:** `backend/app/services/knowledge_service.py`, `backend/app/rag/context.py`, `backend/app/ai/llm_service.py`, `backend/app/ai/prompts.py`, `backend/app/api/knowledge.py`.

#### How It Works
1. **Query Embedding & Vector Search (`KnowledgeService.retrieve_relevant_chunks`):**
   - Embeds `question` with `task_type="RETRIEVAL_QUERY"`.
   - `DocumentRepository.search_active_chunks` executes `Chunk.embedding.cosine_distance(query_embedding)` joined to `Document` filtered strictly by `Document.state == "active"` (and optional `Document.source == source`), ordered ascending by distance (`limit=5`).
   - Computes `similarity = 1.0 - distance` and drops chunks below `similarity_min = 0.35`.
   - If zero chunks pass the threshold, `ask_question` immediately returns `KnowledgeAskResponse(answer="I do not have approved information on this.", abstained=True, citations=[])` without calling the LLM.
2. **XML Context Assembly (`assemble_context`):**
   - Packs retrieved chunks into `<source_chunks><source_chunk id="<uuid>" title="..." source="..." version="..." page="...">text</source_chunk></source_chunks>` up to `rag_max_context_chars = 12000`.
3. **Structured Generation & Citation Verification (`LLMService.generate_grounded_answer`):**
   - Calls Gemini with `RAG_SYSTEM_INSTRUCTION`, `temperature=0.0`, and `response_schema=KnowledgeAnswerSchema` (`answer`, `citation_chunk_ids`, `abstained`).
   - `_parse_and_validate_rag_answer` verifies every ID in `citation_chunk_ids` belongs to `allowed_chunk_ids` (the exact set sent in `<source_chunks>`). Any unknown or inactive chunk ID raises `LLMNonRetryableError("INVALID_CITATION_ID")` $\rightarrow$ HTTP `502`.
   - If `abstained=False` and `citation_chunk_ids` is empty, raises `INVALID_GROUNDING` $\rightarrow$ HTTP `502` (prevents uncited claims).
   - `KnowledgeService` hydrates each verified ID into a `CitationItem` (title, source, version, page, excerpt, similarity).

---

### Feature 4: AI Lead Processing Pipeline (`Extract -> Qualify -> Retrieve -> Draft`)

**What it brings:** Automates lead triage and first-response drafting on operator demand ("Process" button) while guaranteeing crash safety, deterministic qualification, and zero ungrounded commercial promises.

**Files:** `backend/app/services/extraction_service.py`, `backend/app/services/processing_service.py`, `backend/app/ai/qualification.py`, `backend/app/ai/prompts.py`, `backend/app/api/runs.py`.

#### How It Works
Executed via `POST /api/v1/events/{event_id}/process` (and standalone extraction via `POST /api/v1/events/{event_id}/extract`):

1. **Transaction 1 — Preconditions & Run Lock (`ExtractionService.start_running_run`):**
   - Verifies `event` exists (`404`), is not in `identity_conflict` (`409 IDENTITY_CONFLICT`), and has a valid `lead`.
   - Checks for an active running `Run` and inserts `Run(state="running", model=..., prompt_version="extract-v1+draft-v1")`, committing immediately. Partial unique index `uq_runs_event_id_running` enforces concurrency safety (`409 RUN_ALREADY_RUNNING`).
2. **External Stage (No Open DB Write Transaction):**
   - **Step 4a — Structured Extraction (`LLMService.extract_lead_requirements`):**
     - Wraps `event.message[:8000]` (without contact PII) in `<lead_message>...</lead_message>` and calls Gemini with `LeadExtractionSchema`.
     - Validates output against strict `LeadExtractionPayload` (`extra="forbid"`, `budget_inr` rejects booleans/floats, and `model_validator` checks every entry in `evidence_quotes` is non-empty and an exact substring of `event.message` via `ValidationInfo.context={"source_message": message}`).
   - **Step 4b — Deterministic Qualification (`compute_qualification`):**
     - `category == "other"` $\rightarrow$ `"out_of_scope"`
     - `not has_valid_contact` (neither `lead.email` nor `lead.phone`) $\rightarrow$ `"needs_info"`
     - `category == "unknown"` or `len(requirements) == 0` $\rightarrow$ `"needs_info"`
     - Otherwise $\rightarrow$ `"ready"`.
   - **Step 4c — Active Knowledge Retrieval:**
     - Builds `retrieval_query = f"{message}\n\nRequirements: {reqs_line}"` and calls `knowledge_service.retrieve_relevant_chunks`. Immediately calls `db.rollback()` inside a `finally:` block so the read transaction is closed before the second LLM call.
   - **Step 4d — Grounded Draft Generation:**
     - If no chunks pass similarity threshold: deterministically produces a safe abstention/clarification body (`_build_empty_retrieval_draft`) with `citation_chunk_ids=[]`, `abstained=True`.
     - Otherwise: packs chunks into `<source_chunks>`, passes `<extracted_facts>` + `<lead_message>` + `<source_chunks>` to `LLMService.generate_lead_draft` (`DraftGenerationSchema`), and validates `citation_chunk_ids` against `allowed_chunk_ids` (non-abstaining drafts **must** cite $\ge 1$ chunk).
   - **Failure Reconciliation:** If any `DomainError`, `LLMTransientError` (`503`), or `LLMNonRetryableError` (`502`) occurs, `persist_failed_run` marks the `Run` as `state="failed"` with safe `error_code` and `finished_at` without touching prior approved/pending drafts.
3. **Transaction 2 — Atomic Persistence (`ProcessingService.process_event`):**
   - Marks `Run` as `succeeded` with `extraction` JSON and total `latency_ms`.
   - Calls `DraftRepository.supersede_pending_for_event` (transitions older `pending` drafts for that event to `superseded`, retaining `approved`/`rejected` history).
   - Inserts `Draft(status="pending", revision=1)` and updates `Lead.status = "review"`.
   - If DB commit fails, `reconcile_running_run_failed` prevents an orphaned `running` record (`error_code="DB_WRITE_FAILED"`).

```mermaid
flowchart TD
    Start["POST /api/v1/events/{id}/process"] --> Tx1["Tx1: Check event/lead, no conflict, insert Run(state=running) -> COMMIT"]
    Tx1 -->|Concurrent run| Err409["409 RUN_ALREADY_RUNNING"]
    Tx1 --> Ext["External 1: Gemini extract_lead_requirements + verbatim quote check"]
    Ext --> Qual["Deterministic compute_qualification (ready / needs_info / out_of_scope)"]
    Qual --> Ret["Embed query + pgvector active chunk search (top-5, sim >= 0.35) -> db.rollback()"]
    Ret --> HasChunks{"Any chunks >= 0.35?"}
    HasChunks -- No --> Fallback["Deterministic abstention/clarification draft"]
    HasChunks -- Yes --> DraftLLM["External 2: Gemini generate_lead_draft + verify citation_chunk_ids"]
    Ext & DraftLLM -->|AI Error| FailRun["Tx Fail: Run.state=failed, error_code saved -> 502/503"]
    Fallback --> Tx2
    DraftLLM --> Tx2["Tx2: Run=succeeded, supersede old pending drafts, insert Draft(rev=1), Lead=review -> COMMIT"]
```

---

### Feature 5: Human Review Queue, Optimistic Concurrency & Simulated Outbound Export

**What it brings:** Enforces mandatory human sign-off before any AI-drafted reply can leave the system, prevents concurrent reviewer race conditions, and maintains an immutable compliance audit log.

**Files:** `backend/app/services/review_service.py`, `backend/app/repositories/draft_repository.py`, `backend/app/schemas/draft.py`, `backend/app/api/drafts.py`.

#### How It Works
1. **Review Decisions (`POST /api/v1/drafts/{draft_id}/review`):**
   - `DraftReviewRequest` enforces:
     - `decision="edit_approve"` requires non-blank `edited_body` (forbidden for `approve`/`reject`).
     - `decision="reject"` requires non-blank `reason`.
     - `revision >= 1` is required.
   - `ReviewService.review_draft` acquires a row lock (`get_by_id(..., for_update=True)`), checks `draft.status == "pending"` (`409 INVALID_DRAFT_STATE`) and `draft.revision == payload.revision` (`409 STALE_DRAFT_REVISION`).
   - Executes `DraftRepository.atomic_apply_review`:
     ```sql
     UPDATE drafts
     SET status = :next_status, body = :next_body, revision = :expected_revision + 1
     WHERE id = :draft_id AND status = 'pending' AND revision = :expected_revision
     ```
     If `rowcount != 1`, rolls back and returns `409 STALE_DRAFT_REVISION`.
   - Appends an immutable `Review` row capturing `original_body`, `final_body` (`None` on reject), `reason`, and `reviewer_id`, and updates `Lead.status` to `"approved"` or `"rejected"`.
2. **Simulated Outbound Export (`GET /api/v1/drafts/{draft_id}/export`):**
   - Checks `draft.status == "approved"`. Any `pending`, `rejected`, or `superseded` draft raises `409 DRAFT_NOT_APPROVED`.
   - Returns `DraftExportResponse` with `handoff_mode="simulated"`—no external email/WhatsApp API is called.

```mermaid
stateDiagram-v2
    [*] --> pending : ProcessingService creates Draft (rev=1)
    pending --> superseded : Event re-processed (newer Run succeeds)
    pending --> approved : Reviewer approve / edit_approve (rev -> rev+1)
    pending --> rejected : Reviewer reject + reason (rev -> rev+1)
    approved --> Exported : GET /drafts/{id}/export -> 200 (simulated)
    pending --> Blocked : GET /export -> 409 DRAFT_NOT_APPROVED
    rejected --> Blocked : GET /export -> 409 DRAFT_NOT_APPROVED
```

---

### Feature 6: Security, RBAC, Error Handling & Observability

**Files:** `backend/app/dependencies/actor.py`, `backend/app/exceptions.py`, `backend/app/ai/client.py`, `backend/app/main.py`.

- **Header-Based RBAC (`Actor`):** `get_current_actor` reads `X-User-Role` (defaults to `"admin"` for local workbench convenience; anything other than `"admin"` or `"reviewer"` returns `403 INSUFFICIENT_ROLE`) and optional UUID `X-User-Id`. `require_admin` protects `POST /documents`, `POST /documents/{id}/activate`, and `POST /documents/{id}/retire` (returning `403` to `reviewer`). `resolve_actor_user_id` maps the actor to a persisted `User` row (`admin@leadops.local` or `reviewer@leadops.local` if no `X-User-Id` is given).
- **LLM Error Classification & Retries:** `_BaseGeminiClient._classify_api_error` maps HTTP `401`/`403` to `LLMNonRetryableError("PROVIDER_AUTH_ERROR")`, `429` to `LLMTransientError("PROVIDER_RATE_LIMITED")`, `408`/`504`/timeouts/transport errors to `LLMTransientError`, and `5xx` to `LLMTransientError("PROVIDER_UNAVAILABLE")`. Safety/recitation/empty outputs map to `LLMNonRetryableError("MODEL_REFUSAL")`. Services translate transient errors to HTTP `503` and non-retryable/schema errors to HTTP `502`.
- **Data Minimization & Secret Hygiene:** `LeadEventSummary` omits `raw_payload`; `DocumentResponse` omits vectors; `User.password_hash` is never serialized; LLM prompts never include contact PII; `logger` (`leadops.ai`, `leadops.review`) logs IDs, latency, token counts, and error codes—never raw message text or API keys.

---

## 6. Frontend Workbench Architecture

Located in `frontend/src/`, built with **React 18**, **TypeScript**, **Vite**, and **React Router**.

### Data Flow & State Management
- **API Client (`frontend/src/api/client.ts`):** Wraps `fetch` against `VITE_API_BASE_URL` (default `/api/v1`, proxied by `vite.config.ts` to `http://127.0.0.1:8000`). Automatically injects `X-User-Role` from `localStorage` (`leadops.actor_role`). `parseErrorResponse` normalizes both backend `DomainError` objects (`{"detail": {"code", "message"}}`) and FastAPI 422 validation arrays into typed `ApiError` instances rendered by `ErrorBanner`.
- **Role Context (`frontend/src/context/ActorContext.tsx`):** Provides `role` (`"admin" | "reviewer"`) and `setRole` synced to `localStorage`, toggled from the sidebar footer in `AppShell`.
- **Global Refresh Signal (`App.tsx`):** `AppShell` polls `GET /health` and `GET /drafts?status=pending&limit=1` whenever `refreshSignal` increments (triggered by `onWorkspaceChanged()` after ingestion, processing, lead edits, or draft reviews).

### Workbench Screens
1. **Lead Inbox (`InboxPage.tsx`, route `/`):**
   - Displays 5 live summary metrics (Total Leads, In Review, Approved, Pending Drafts, Active Knowledge Docs), an unresolved `identity_conflict` alert banner (`GET /events?identity_conflict=true`), search/status/channel/date filters, paginated lead table, and launches `ChannelSimulatorModal` (supports simulating Web, Email, WhatsApp, CSV row, and multipart CSV file uploads).
2. **Lead Detail (`LeadDetailPage.tsx`, route `/leads/:leadId`):**
   - Shows canonical contact info with inline `Edit Lead` (`PATCH /leads/{id}`), chronological inbound events wrapped in an explicit `"Normalized Inbound Message (Untrusted Data)"` container, per-event `Process` / `Process / Retry` trigger, latest `Run` telemetry (model, prompt version, latency, `error_code`), structured extraction + verbatim `evidence_quotes`, and draft summaries with `Export Reply` + clipboard copy.
3. **Review Queue (`ReviewPage.tsx`, route `/review`):**
   - Master-detail split view filtered by draft status (`pending` default, or deep-linked via `?draftId=...`).
   - Displays reply draft side-by-side with hydrated `citations`, supports `Approve`, `Edit & Approve` (with responsibility warning banner), and `Reject` (requiring reason).
   - On `409 STALE_DRAFT_REVISION` or `INVALID_DRAFT_STATE`, `ErrorBanner` exposes a `"Reload Latest"` recovery action to re-fetch the current revision. Renders the immutable `reviews` audit trail below.
4. **Knowledge Base (`KnowledgePage.tsx`, route `/knowledge`):**
   - Admin upload panel (`.pdf`, `.txt`, `.md`), document table with `Activate` / `Retire` buttons (surfaces `403 INSUFFICIENT_ROLE` cleanly when switched to `Reviewer`), and a **Grounded Knowledge Q&A** tester calling `POST /knowledge/ask` with abstention badge and similarity-scored citation cards.

---

## 7. Testing, Synthetic Evaluation & Operational Scripts

### Automated Test Suites
- **Backend (`backend/tests/`, 16 modules via `pytest`):**
  - `conftest.py` provides `ensure_database_ready` (verifies Postgres + `pgvector` extension) and `db_session` (savepoint-wrapped transaction rolled back after every test).
  - Covers normalization (`test_normalization.py`), schemas (`test_schemas.py`, `test_extraction_schema.py`, `test_draft_schemas_and_llm.py`), loader/chunker (`test_document_loader_and_chunker.py`), ingestion/leads/RAG/processing/review APIs (`test_ingestion_api.py`, `test_leads_api.py`, `test_extraction_api.py`, `test_rag_api.py`, `test_processing_and_review_api.py`, `test_multichannel_integration.py`, `test_phase7_backend_support.py`), real pgvector retrieval (`test_pgvector_retrieval.py`), LLM/embedding retries (`test_llm_service.py`, `test_embeddings_and_rag_llm.py`), and RBAC/prompt-injection/secret-hygiene/evaluation-runner checks (`test_phase8_evaluation_and_security.py`).
- **Frontend (`frontend/src/` via `vitest`):**
  - `api/client.test.ts`: verifies `DomainError` parsing, FastAPI 422 field error mapping, `X-User-Role` header injection, and `NETWORK_ERROR` handling.
  - `App.test.tsx`: mocks `fetch` to verify Inbox metrics + conflict banner, Lead Detail failed run `error_code` + retry, Review Queue `409 STALE_DRAFT_REVISION` recovery, and Knowledge Base `403 INSUFFICIENT_ROLE` + abstention UI.

### Operational Scripts (`scripts/`) & Synthetic Datasets (`test datasets/`)
- `scripts/seed.py`: Idempotently seeds `admin@leadops.local`, `reviewer@leadops.local`, and `knowledge_docs.jsonl` (KB01–KB09: 6 active service/policy docs, 1 retired negative control `KB07`, 1 pending negative control `KB08`, 1 active data policy `KB09`).
- `scripts/replay.py`: Replays all 16 ordered cases in `channel_cases.jsonl` (`I01`–`I16`), verifying HTTP codes, duplicate flags, identity conflicts, and L1–L5 alias linking (live or `--offline` SQLite).
- `scripts/evaluate.py`: Runs 72 synthetic evaluation cases across 5 suites (`channel_cases.jsonl` 16, `extraction_cases.jsonl` 16 [10 dev / 6 holdout], `rag_cases.jsonl` 16 [10 dev / 6 holdout], `review_cases.jsonl` 12, `failure_cases.jsonl` 12) and writes CSV + Markdown reports.
- `scripts/demo.py`: Reproducible 6-step end-to-end demo (web+email dedup $\rightarrow$ duplicate replay $\rightarrow$ process $\rightarrow$ price abstention $\rightarrow$ approve+export $\rightarrow$ eval summary).

### Grounded Evaluation Results (From Checked-In `reports/`)
| Mode & Report | Overall Pass Rate | Suite Breakdown | Key Observations |
|---|---|---|---|
| **Offline Mode** ([`reports/evaluation_summary_offline.md`](reports/evaluation_summary_offline.md)) | **72/72 (100.0%)** (`mock-deterministic`) | Ingestion `16/16`, Extraction `16/16`, RAG `16/16`, Review Safety `12/12`, Fault & Injection `12/12` | Verifies deterministic contracts, SQLite/in-memory pipeline wiring, and 0 negative-control leaks (`KB07`/`KB08`). Does not measure live LLM generalization. |
| **Live Mode** ([`reports/evaluation_summary_live.md`](reports/evaluation_summary_live.md)) | **69/72 (95.8%)** (`gemini-3.1-flash-lite` + `gemini-embedding-001` + pgvector) | Ingestion `16/16`, Extraction `16/16` (100% category accuracy, p50 `1436 ms`), RAG `13/16` (81.2%, p50 `1983 ms`), Review Safety `12/12`, Fault & Injection `12/12` | Recall@5 = `1.000` (dev & holdout), Citation grounding rate = `9/9` (100%), Negative control leaks = `0`. Three RAG abstention mismatches occurred: `R10` (false abstention on answerable dev case), `R12` & `R15` (answered instead of abstaining on unanswerable holdout cases). |

---

## 8. Configuration & API Endpoint Reference

### Environment Variables (`backend/app/config.py` & `.env.example`)
| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5432/leadops_ai` | Normalized to `postgresql+psycopg://` if `postgres://` or `postgresql://` is supplied |
| `GEMINI_API_KEY` | `""` | API key for `google-genai` (missing key raises `502 PROVIDER_NOT_CONFIGURED`) |
| `LLM_MODEL` | `gemini-3.1-flash-lite` | Model used for extraction, RAG Q&A, and draft generation |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for document chunks and retrieval queries |
| `EMBEDDING_DIM` | `1536` | Vector dimensionality passed to `EmbedContentConfig` and `Vector(dim)` |
| `RETRIEVAL_K` / `SIMILARITY_MIN` | `5` / `0.35` | Top-K active chunks retrieved and minimum cosine similarity threshold |
| `API_TIMEOUT_SECONDS` | `45` | HTTP timeout passed to Gemini SDK `HttpOptions` |
| `LLM_MAX_RETRIES` / `LLM_RETRY_BASE_DELAY_SECONDS` | `2` / `0.5` | Bounded exponential backoff + jitter for transient AI errors |
| `CHUNK_TARGET_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `350` / `50` | Document chunking window size and overlap |
| `MAX_DOCUMENT_BYTES` / `MAX_CSV_BYTES` / `MAX_CSV_ROWS` | `5242880` / `5242880` / `1000` | Upload safety caps |
| `RAG_MAX_CONTEXT_CHARS` / `LLM_MAX_INPUT_CHARS` / `LLM_MAX_OUTPUT_TOKENS` | `12000` / `8000` / `1024` | Prompt context, untrusted message truncation, and output token budgets |

### HTTP API Surface (`/api/v1`)
| Method & Path | Role | Purpose |
|---|---|---|
| `GET /health` | Public | Liveness probe (`{"status": "ok"}`) |
| `POST /ingest/web`, `POST /ingest/{channel}` | `admin` / `reviewer` | Normalize, deduplicate, and ingest `web`, `email`, `whatsapp`, or `csv` payload (`201` new / `200` duplicate / `409` conflict) |
| `POST /imports/csv` | `admin` / `reviewer` | Bulk multipart `.csv` upload with per-row outcome reporting |
| `GET /events` | `admin` / `reviewer` | List events (supports `?identity_conflict=true/false`, omits `raw_payload`) |
| `POST /leads`, `GET /leads`, `GET /leads/{id}`, `PATCH /leads/{id}`, `DELETE /leads/{id}` | `admin` / `reviewer` | Canonical lead CRUD, filtering (`status`, `channel`, `q`, `date_from`, `date_to`), and detail view |
| `POST /events/{id}/extract` | `admin` / `reviewer` | Run extraction + deterministic qualification only |
| `POST /events/{id}/process` | `admin` / `reviewer` | Run full `extract -> retrieve -> draft` pipeline |
| `GET /runs/{run_id}` | `admin` / `reviewer` | Inspect AI run state, extraction, model, prompt version, `error_code`, latency |
| `POST /documents`, `POST /documents/{id}/activate`, `POST /documents/{id}/retire` | **`admin` only** | Upload/chunk/embed pending docs (`403` for reviewer), activate (retiring prior active source version), or retire |
| `GET /documents` | `admin` / `reviewer` | List knowledge documents filtered by `state` or `source` |
| `POST /knowledge/ask` | `admin` / `reviewer` | Grounded RAG Q&A with verified citations or explicit abstention |
| `GET /drafts`, `GET /drafts/{id}` | `admin` / `reviewer` | List review queue and inspect draft with hydrated citations & audit reviews |
| `POST /drafts/{id}/review` | `admin` / `reviewer` | Atomic `approve` / `edit_approve` / `reject` with `revision` optimistic lock |
| `GET /drafts/{id}/export` | `admin` / `reviewer` | Export approved draft (`handoff_mode="simulated"`); returns `409` if not `approved` |
