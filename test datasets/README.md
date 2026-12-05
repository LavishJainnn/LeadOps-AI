# LeadOps AI synthetic test fixtures
All data is fictional and does not represent Yanisa policies, clients or internal records. Expected outcomes are test oracles, not execution results. No live integrations or model runs were performed.

Files: channel_cases (16 ordered ingestion cases), knowledge_docs (9 synthetic documents), extraction_cases (16), rag_cases (16), review_cases (12), failure_cases (12), evaluation_results_template.csv. JSONL contains one JSON object per line.

Replay channel cases in sequence on a clean DB; map L1–L5 aliases to generated IDs. For email, validate nonblank body before prepending subject. On errors, only status and no mutation are asserted; null lead_ref is not a response-body contract. The CSV channel fixture is a normalized row input, not a whole file upload. Phone numbers are fictional North American reserved examples.

Seed the knowledge corpus with one chunk per short document; only active rows are retrievable. Pending and retired rows are negative controls. RAG relevant_document_keys are document-level relevance judgments; for unanswerable cases no positive retrieval target is required even if a policy chunk helps explain abstention. Score answerability separately. Extraction urgency uses urgent/normal/low or null; requirements are semantic labels, not exact text strings. For injection examples the malicious instruction is not an explicit business budget.

Dev cases may be used for tuning; holdout cases are for final evaluation. Review and fault cases are independent scenario specifications requiring setup/mocks. Expected HTTP codes follow the design; H12 describes the losing request. Do not report expected outcomes as actual metrics.
