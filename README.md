# LeadOps AI

Intelligent Sales & Knowledge Assistant — internal sales workbench built with FastAPI, PostgreSQL + pgvector, SQLAlchemy 2.x, Alembic, and Gemini 3.8 API.

## Repository Structure

```text
LeadOps AI/
├── backend/
│   ├── alembic/             # Database migrations (pgvector + schema)
│   ├── app/
│   │   ├── api/             # FastAPI routers (/api/v1/health, /api/v1/leads)
│   │   ├── models/          # SQLAlchemy 2.x ORM models
│   │   ├── repositories/    # Database query layer
│   │   ├── schemas/         # Pydantic v2 contracts
│   │   ├── services/        # Business logic & transaction boundaries
│   │   ├── config.py        # Environment settings
│   │   ├── db.py            # SQLAlchemy engine & session dependency
│   │   ├── exceptions.py    # Domain error definitions
│   │   └── main.py          # FastAPI app factory
│   ├── tests/               # pytest unit & API tests
│   ├── alembic.ini
│   └── requirements.txt
├── compose.yaml             # PostgreSQL + pgvector & backend services
├── .env.example
└── .gitignore
```

## Local Setup (Phase 1)

1. Copy environment template and configure `DATABASE_URL` and `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Activate the Python virtual environment and run Alembic migrations:
   ```powershell
   cd backend
   .\.venv\Scripts\python.exe -m alembic upgrade head
   ```
3. Start the FastAPI server:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
   ```
4. Open Swagger UI at `http://127.0.0.1:8000/docs`.
5. Run tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
