# LeadOps AI Evaluation Summary (OFFLINE mode)

- **Generated at (UTC):** `2026-12-05T11:18:19.739029Z`
- **Model:** `mock-deterministic`
- **Embedding model:** `mock-deterministic-embedding`
- **Settings:** `{"llm_model": "mock-deterministic", "embedding_model": "mock-deterministic-embedding", "embedding_dim": 1536, "retrieval_k": 5, "similarity_min": 0.35, "extraction_prompt_version": "extract-v1", "rag_prompt_version": "rag-v1", "draft_prompt_version": "draft-v1"}`
- **Overall pass rate:** `72/72` (100.0%)

> **Caveat:** All datasets (`test datasets/*.jsonl`) are small synthetic portfolio fixtures. Offline mode uses deterministic mock model/embedding responses to verify contracts and pipelines; it does not measure live LLM generalization.

## Suite Summary

| Suite | Passed / Total | Rate | p50 Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|
| Ingestion (`channel_cases.jsonl`) | 16/16 | 100.0% | 14.0 | 63.0 |
| Extraction (`extraction_cases.jsonl`) | 16/16 | 100.0% | 0.0 | 0.0 |
| RAG & Retrieval (`rag_cases.jsonl`) | 16/16 | 100.0% | 0.0 | 0.0 |
| Review Safety (`review_cases.jsonl`) | 12/12 | 100.0% | 14.0 | 31.0 |
| Fault & Injection (`failure_cases.jsonl`) | 12/12 | 100.0% | 16.0 | 78.0 |

## Extraction Accuracy (Dev vs Holdout)

- **Category accuracy (overall, n=16):** 100.0% (target >= 90%)
- **Category accuracy (dev, n=10):** 100.0%
- **Category accuracy (holdout, n=6):** 100.0%
- **Token usage (extraction):** input=564, output=672

## Retrieval, Groundedness & Abstention (Dev vs Holdout)

- **Recall@5 (answerable overall, n=8):** 1.000 (target >= 0.800)
- **Recall@5 (dev, n=6):** 1.000
- **Recall@5 (holdout, n=2):** 1.000
- **Abstention accuracy (unanswerable, n=8):** 8/8 (100.0%)
- **False abstention rate (answerable, n=8):** 0/8 (0.0%)
- **Citation grounding rate (non-abstained, n=8):** 8/8 (100.0%)
- **Negative control leaks (KB07 retired / KB08 pending):** 0

## Failed Cases

None — all cases passed.
