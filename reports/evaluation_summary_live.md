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
- **Negative control leaks (KB07 retired / KB08 pending):** 0

## Failed Cases

- `R10` (rag): expected `{"keys":["KB02","KB09"],"abstained":false}`, actual `{"retrieved":["KB09","KB02","KB01","KB06","KB05"],"abstained":true,"citations":0}` — split=dev; retrieved=['KB09', 'KB02', 'KB01', 'KB06', 'KB05']; recall@5=1.0; ret_ms=796; citations=0; abstention_mismatch:True!=False
- `R12` (rag): expected `{"keys":[],"abstained":true}`, actual `{"retrieved":["KB03","KB06","KB01","KB05","KB04"],"abstained":false,"citations":1}` — split=holdout; retrieved=['KB03', 'KB06', 'KB01', 'KB05', 'KB04']; recall@5=n/a; ret_ms=750; citations=1; abstention_mismatch:False!=True
- `R15` (rag): expected `{"keys":[],"abstained":true}`, actual `{"retrieved":["KB05","KB04","KB06","KB03","KB09"],"abstained":false,"citations":1}` — split=holdout; retrieved=['KB05', 'KB04', 'KB06', 'KB03', 'KB09']; recall@5=n/a; ret_ms=797; citations=1; abstention_mismatch:False!=True