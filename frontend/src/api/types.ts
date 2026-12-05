export type ActorRole = "admin" | "reviewer";

export type LeadStatus = "new" | "review" | "approved" | "rejected";
export type ChannelType = "web" | "email" | "whatsapp" | "csv";
export type ServiceCategory =
  | "tech"
  | "growth"
  | "media"
  | "coworking"
  | "other"
  | "unknown";
export type UrgencyLevel = "urgent" | "normal" | "low";
export type QualificationStatus = "ready" | "needs_info" | "out_of_scope";
export type RunState = "running" | "succeeded" | "failed";
export type DocumentState = "pending" | "active" | "retired";
export type DraftStatus = "pending" | "approved" | "rejected" | "superseded";
export type ReviewDecision = "approve" | "edit_approve" | "reject";

export interface HealthResponse {
  status: string;
}

export interface LeadResponse {
  id: string;
  name: string | null;
  email: string | null;
  phone: string | null;
  company: string | null;
  status: LeadStatus;
  created_at: string;
  updated_at: string;
  missing_contact: boolean;
}

export interface LeadListResponse {
  items: LeadResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface LeadUpdatePayload {
  name?: string | null;
  email?: string | null;
  phone?: string | null;
  company?: string | null;
  status?: LeadStatus;
}

export interface LeadEventSummary {
  id: string;
  lead_id: string | null;
  channel: ChannelType;
  external_id: string;
  occurred_at: string;
  message: string;
  subject: string | null;
  identity_conflict: boolean;
  created_at: string;
}

export interface EventListResponse {
  items: LeadEventSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface StoredLeadExtraction {
  category: ServiceCategory;
  requirements: string[];
  budget_inr: number | null;
  urgency: UrgencyLevel | null;
  evidence_quotes: string[];
  qualification: QualificationStatus;
}

export interface RunResponse {
  id: string;
  event_id: string;
  state: RunState;
  extraction: StoredLeadExtraction | null;
  model: string;
  prompt_version: string;
  error_code: string | null;
  latency_ms: number | null;
  created_at: string;
  finished_at: string | null;
}

export interface LeadDraftSummary {
  id: string;
  run_id: string;
  body: string;
  citation_chunk_ids: string[];
  status: DraftStatus;
  revision: number;
  created_at: string;
}

export interface LeadDetailResponse extends LeadResponse {
  events: LeadEventSummary[];
  latest_drafts: LeadDraftSummary[];
  latest_qualification: QualificationStatus | null;
  latest_extraction: StoredLeadExtraction | null;
  latest_run: RunResponse | null;
}

export interface IngestResponse {
  event_id: string;
  lead_id: string | null;
  channel: ChannelType;
  external_id: string;
  duplicate: boolean;
  identity_conflict: boolean;
  missing_contact: boolean;
  occurred_at: string;
}

export interface CsvImportRowResult {
  row_number: number;
  row_id: string | null;
  status: number;
  outcome: "created" | "duplicate" | "conflict" | "error";
  event_id: string | null;
  lead_id: string | null;
  duplicate: boolean;
  identity_conflict: boolean;
  missing_contact: boolean;
  error_code: string | null;
  error_message: string | null;
}

export interface CsvImportResponse {
  filename: string;
  total_rows: number;
  created_count: number;
  duplicate_count: number;
  conflict_count: number;
  error_count: number;
  results: CsvImportRowResult[];
}

export interface DocumentResponse {
  id: string;
  fixture_key: string | null;
  title: string;
  source: string;
  version: number;
  content_hash: string;
  state: DocumentState;
  created_by: string;
  created_at: string;
}

export interface DocumentListResponse {
  items: DocumentResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface CitationItem {
  chunk_id: string;
  document_id: string;
  title: string;
  source: string;
  version: number;
  page_number: number | null;
  excerpt: string;
  similarity: number | null;
}

export interface KnowledgeAskRequest {
  question: string;
  source?: string | null;
}

export interface KnowledgeAskResponse {
  answer: string;
  abstained: boolean;
  citations: CitationItem[];
}

export interface ReviewResponse {
  id: string;
  draft_id: string;
  reviewer_id: string;
  decision: ReviewDecision;
  original_body: string;
  final_body: string | null;
  reason: string | null;
  created_at: string;
}

export interface DraftResponse {
  id: string;
  run_id: string;
  event_id: string;
  lead_id: string;
  body: string;
  citation_chunk_ids: string[];
  citations: CitationItem[];
  status: DraftStatus;
  revision: number;
  created_at: string;
  lead_name: string | null;
  lead_email: string | null;
  lead_phone: string | null;
  lead_status: LeadStatus | null;
  extraction: StoredLeadExtraction | null;
  reviews: ReviewResponse[];
}

export interface DraftListResponse {
  items: DraftResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface ProcessEventResponse {
  run_id: string;
  draft_id: string;
  run: RunResponse;
  draft: DraftResponse;
  abstained: boolean;
  clarification_needed: boolean;
}

export interface DraftReviewRequest {
  decision: ReviewDecision;
  revision: number;
  edited_body?: string | null;
  reason?: string | null;
}

export interface DraftExportResponse {
  draft_id: string;
  lead_id: string;
  status: "approved";
  body: string;
  citation_chunk_ids: string[];
  handoff_mode: "simulated";
}

export interface ValidationFieldError {
  field: string;
  message: string;
}
