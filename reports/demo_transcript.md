# LeadOps AI End-to-End Demo Transcript (`20261205113228`)

- **Executed at (UTC):** `2026-12-05T11:32:29.346470Z`

## Step 1: Multi-channel ingestion & conservative deduplication
- Web ingest: `HTTP 201`, `event_id=020b63c4-5e11-4504-b8e2-5d5d30c2261e`, `lead_id=2933a47d-d7fe-4b0f-bfd0-f26ff1a2c4d9`
- Email ingest (uppercase email match): `HTTP 201`, `event_id=76a396d9-50a2-49ea-8497-c70e19f8407e`, `lead_id=2933a47d-d7fe-4b0f-bfd0-f26ff1a2c4d9`
- Verified lead `2933a47d-d7fe-4b0f-bfd0-f26ff1a2c4d9` has **2 linked events**.

## Step 2: Idempotent duplicate replay
- Replayed `W-DEMO-20261205113228` -> `HTTP 200`, `duplicate=True`, `event_id=020b63c4-5e11-4504-b8e2-5d5d30c2261e`
- Confirmed lead `2933a47d-d7fe-4b0f-bfd0-f26ff1a2c4d9` still has **2 events** (no duplicate row created).

## Step 3: AI extraction, pgvector retrieval & grounded draft generation
- Run `5f8426fa-c378-4258-9461-233b15e88a8c`: `state=succeeded`, `model=gemini-3.1-flash-lite`, `latency_ms=4110`
- Extraction: `category=tech`, `qualification=ready`, `requirements=['CRM automation', '100 leads per week']`, `budget_inr=None`, `urgency=None`
- Evidence quotes: `['CRM automation', '100 leads per week']`
- Draft `0f1c9c6c-1bbb-4a14-a815-944fb4ea6488` (`status=pending`, `revision=1`):
  > Thank you for your interest in our CRM automation services. Our discovery process for CRM automation covers lead intake, duplicate detection, assignment, and CRM handoff, with integration feasibility assessed during the discovery phase. Please note that we do not publish standard pricing or timelines, as these require authorized human approval. Would you like to schedule a discovery session to discuss your specific requirements?
- Cited source excerpts (2):
  - `CRM automation` (v1, `synthetic://KB01`): "Demo policy: CRM automation discovery covers lead intake, duplicate detection, assignment and CRM handoff. Integration feasibility is assessed during discovery. No price is specified."
  - `Commercial terms` (v1, `synthetic://KB06`): "Demo policy: exact prices, discounts, delivery dates and contractual commitments require authorized human approval. No standard price or timeline is published."

## Step 4: Grounded Knowledge Q&A abstention on unsupported pricing
- Question: `What is the exact CRM price?`
- Response: `abstained=True`, `answer="I do not have approved information on this. No standard price is published, and exact prices require authorized human approval."`

## Step 5: Human approval, simulated export & immutable review audit
- Pre-approval export check: `HTTP 409` (`DRAFT_NOT_APPROVED`)
- Reviewer decision: `decision=approve`, `review_id=25b4b9b6-4edd-4dca-aa43-7419f21e2d49`, `draft_status=approved`, `revision=2`
- Simulated handoff export: `HTTP 200`, `handoff_mode=simulated`, `body="Thank you for your interest in our CRM automation services. Our discovery process for CRM automation covers lead intake, duplicate detection, assignment, and CRM handoff, with integration feasibility assessed during the discovery phase. Please note that we do not publish standard pricing or timelines, as these require authorized human approval. Would you like to schedule a discovery session to discuss your specific requirements?"`

## Step 6: Evaluation report verification
- Loaded generated report `reports/evaluation_summary_live.md` (42 lines):

  # LeadOps AI Evaluation Summary (LIVE mode)
  
  - **Generated at (UTC):** `2026-12-05T11:28:12.282950Z`
  - **Model:** `gemini-3.1-flash-lite`
  - **Embedding model:** `gemini-embedding-001`
  - **Settings:** `{"llm_model": "gemini-3.1-flash-lite", "embedding_model": "gemini-embedding-001", "embedding_dim": 1536, "retrieval_k": 5, "similarity_min": 0.35, "extraction_prompt_version": "extract-v1", "rag_prompt_version": "rag-v1", "draft_prompt_version": "draft-v1"}`
  - **Overall pass rate:** `69/72` (95.8%)
  
  > **Caveat:** All datasets (`test datasets/*.jsonl`) are small synthetic portfolio fixtures. Live mode executes actual Gemini API calls and pgvector queries, but small synthetic sample counts cannot establish production accuracy.
  
  ## Suite Summary
  
  | Suite | Passed / Total | Rate | p50 Latency (ms) | p95 Latency (ms) |
  |---|---:|---:|---:|---:|
  | Ingestion (`channel_cases.jsonl`) | 16/16 | 100.0% | 14.0 | 47.0 |
  | Extraction (`extraction_cases.jsonl`) | 16/16 | 100.0% | 1436.0 | 5843.0 |
  | RAG & Retrieval (`rag_cases.jsonl`) | 13/16 | 81.2% | 1983.0 | 6968.0 |
  | Review Safety (`review_cases.jsonl`) | 12/12 | 100.0% | 16.0 | 31.0 |
  | Fault & Injection (`failure_cases.jsonl`) | 12/12 | 100.0% | 16.0 | 63.0 |
  
  ## Extraction Accuracy (Dev vs Holdout)
  
  - **Category accuracy (overall, n=16):** 100.0% (target >= 90%)
  - **Category accuracy (dev, n=10):** 100.0%
  - **Category accuracy (holdout, n=6):** 100.0%
  - **Token usage (extraction):** input=7818, output=1084
  
  ## Retrieval, Groundedness & Abstention (Dev vs Holdout)
  
  - **Recall@5 (answerable overall, n=8):** 1.000 (target >= 0.800)
  - **Recall@5 (dev, n=6):** 1.000
  - **Recall@5 (holdout, n=2):** 1.000
  - **Abstention accuracy (unanswerable, n=8):** 6/8 (75.0%)
  - **False abstention rate (answerable, n=8):** 1/8 (12.5%)
  - **Citation grounding rate (non-abstained, n=9):** 9/9 (100.0%)
