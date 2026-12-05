import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Check, Copy, Edit3, RefreshCw, XCircle } from "lucide-react";
import { ApiError, draftsApi, normalizeUnknownError } from "../api/client";
import type {
  DraftExportResponse,
  DraftResponse,
  DraftStatus,
} from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { formatInr, formatRelativeTime, formatTimestamp } from "../utils/format";
import "./ReviewPage.css";

export function ReviewPage({
  onWorkspaceChanged,
}: {
  onWorkspaceChanged: () => void;
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialDraftId = searchParams.get("draftId");

  const [statusFilter, setStatusFilter] = useState<DraftStatus | "">(
    initialDraftId ? "" : "pending"
  );
  const [queue, setQueue] = useState<DraftResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(initialDraftId);
  const [selectedDraft, setSelectedDraft] = useState<DraftResponse | null>(null);

  const [loadingQueue, setLoadingQueue] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [queueError, setQueueError] = useState<ApiError | null>(null);
  const [actionError, setActionError] = useState<ApiError | null>(null);

  const [mode, setMode] = useState<"view" | "edit" | "reject">("view");
  const [editedBody, setEditedBody] = useState("");
  const [rejectReason, setRejectReason] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const [exportResult, setExportResult] = useState<DraftExportResponse | null>(null);
  const [copied, setCopied] = useState(false);

  const loadQueue = useCallback(
    async (keepSelectionId?: string | null) => {
      setLoadingQueue(true);
      setQueueError(null);
      try {
        const res = await draftsApi.list({
          limit: 50,
          offset: 0,
          status: statusFilter,
        });
        setQueue(res.items);
        setTotal(res.total);

        const targetId = keepSelectionId ?? selectedId;
        if (targetId && res.items.some((d) => d.id === targetId)) {
          setSelectedId(targetId);
        } else if (res.items.length > 0 && !targetId) {
          setSelectedId(res.items[0].id);
        } else if (res.items.length > 0 && targetId && statusFilter) {
          // If current selection moved out of filtered list, pick first remaining item unless explicit draftId
          setSelectedId(res.items[0].id);
        }
      } catch (err) {
        setQueueError(normalizeUnknownError(err));
      } finally {
        setLoadingQueue(false);
      }
    },
    [statusFilter, selectedId]
  );

  const loadDraftDetail = useCallback(async (draftId: string) => {
    setLoadingDetail(true);
    setActionError(null);
    setExportResult(null);
    try {
      const detail = await draftsApi.getDetail(draftId);
      setSelectedDraft(detail);
      setEditedBody(detail.body);
      setRejectReason("");
      setMode("view");
    } catch (err) {
      setActionError(normalizeUnknownError(err));
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  useEffect(() => {
    void loadQueue(initialDraftId);
  }, [statusFilter]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (selectedId) {
      void loadDraftDetail(selectedId);
    } else {
      setSelectedDraft(null);
    }
  }, [selectedId, loadDraftDetail]);

  const selectDraft = (draftId: string) => {
    setSelectedId(draftId);
    setSearchParams({ draftId });
  };

  const handleReviewDecision = async (
    decision: "approve" | "edit_approve" | "reject"
  ) => {
    if (!selectedDraft) return;
    setActionError(null);
    setSubmitting(true);

    try {
      const updated = await draftsApi.review(selectedDraft.id, {
        decision,
        revision: selectedDraft.revision,
        edited_body: decision === "edit_approve" ? editedBody : undefined,
        reason: decision === "reject" ? rejectReason : undefined,
      });
      setSelectedDraft(updated);
      setEditedBody(updated.body);
      setRejectReason("");
      setMode("view");
      await loadQueue(updated.id);
      onWorkspaceChanged();
    } catch (err) {
      setActionError(normalizeUnknownError(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleExport = async () => {
    if (!selectedDraft) return;
    setActionError(null);
    try {
      const res = await draftsApi.exportApproved(selectedDraft.id);
      setExportResult(res);
    } catch (err) {
      setActionError(normalizeUnknownError(err));
    }
  };

  const handleCopyExport = async () => {
    if (!exportResult) return;
    try {
      await navigator.clipboard.writeText(exportResult.body);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore if clipboard blocked
    }
  };

  const isStaleError =
    actionError instanceof ApiError &&
    (actionError.code === "STALE_DRAFT_REVISION" ||
      actionError.code === "INVALID_DRAFT_STATE");

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Review Queue</h1>
          <p className="page-subtitle">
            Verify claims against supporting source excerpts before approving any reply for simulated handoff.
          </p>
        </div>
        <div className="page-actions">
          <button
            type="button"
            className="btn"
            onClick={() => {
              void loadQueue(selectedId);
              if (selectedId) void loadDraftDetail(selectedId);
            }}
            disabled={loadingQueue}
          >
            <RefreshCw size={14} />
            <span>Refresh</span>
          </button>
        </div>
      </header>

      {queueError && (
        <div style={{ marginBottom: 16 }}>
          <ErrorBanner error={queueError} onDismiss={() => setQueueError(null)} />
        </div>
      )}

      <div className="review-split">
        {/* Left Master Queue */}
        <section className="card queue-card" aria-label="Draft queue list">
          <div className="queue-filters">
            <select
              className="select"
              style={{ width: "auto", flex: 1 }}
              aria-label="Filter review queue by status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as DraftStatus | "");
                setSelectedId(null);
              }}
            >
              <option value="pending">Pending Review</option>
              <option value="approved">Approved</option>
              <option value="rejected">Rejected</option>
              <option value="superseded">Superseded</option>
              <option value="">All Drafts</option>
            </select>
            <span className="mono tabular" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
              {total}
            </span>
          </div>

          <div className="queue-list">
            {loadingQueue && queue.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-title">Loading drafts…</p>
              </div>
            ) : queue.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-title">Queue is clear</p>
                <p className="empty-state-desc">
                  No drafts match this status filter.
                </p>
              </div>
            ) : (
              queue.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`queue-item ${selectedId === item.id ? "selected" : ""}`}
                  onClick={() => selectDraft(item.id)}
                >
                  <div className="queue-item-top">
                    <span className="queue-item-name">
                      {item.lead_name || item.lead_email || item.lead_phone || "Unnamed Lead"}
                    </span>
                    <StatusBadge value={item.status} />
                  </div>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 6,
                      fontSize: 11.5,
                      color: "var(--text-secondary)",
                    }}
                  >
                    {item.extraction && (
                      <StatusBadge value={item.extraction.qualification} />
                    )}
                    <span className="mono tabular">rev {item.revision}</span>
                    <span>·</span>
                    <span className="tabular">{formatRelativeTime(item.created_at)}</span>
                  </div>
                  <p className="queue-item-preview">{item.body}</p>
                </button>
              ))
            )}
          </div>
        </section>

        {/* Right Review Workspace */}
        <section className="workspace-stack">
          {!selectedDraft ? (
            <div className="card empty-state">
              <p className="empty-state-title">
                {loadingDetail ? "Loading draft…" : "Select a draft to review"}
              </p>
              <p className="empty-state-desc">
                Choose a draft from the left queue to inspect its citations and record a decision.
              </p>
            </div>
          ) : (
            <>
              {/* Lead Context Strip */}
              <div className="card" style={{ padding: "14px 18px" }}>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <strong style={{ fontSize: 15 }}>
                        {selectedDraft.lead_name || "Unnamed Lead"}
                      </strong>
                      <StatusBadge value={selectedDraft.status} showDot />
                      {selectedDraft.extraction && (
                        <StatusBadge value={selectedDraft.extraction.qualification} />
                      )}
                      <span className="mono tabular" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                        rev {selectedDraft.revision}
                      </span>
                    </div>
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: 10,
                        marginTop: 4,
                        fontSize: 12.5,
                        color: "var(--text-secondary)",
                      }}
                    >
                      <span>{selectedDraft.lead_email || "No email"}</span>
                      <span>·</span>
                      <span className="mono">{selectedDraft.lead_phone || "No phone"}</span>
                      {selectedDraft.extraction && (
                        <>
                          <span>·</span>
                          <span>
                            Category:{" "}
                            <strong style={{ color: "var(--text-primary)" }}>
                              {selectedDraft.extraction.category}
                            </strong>
                          </span>
                          <span>·</span>
                          <span>
                            Budget:{" "}
                            <strong style={{ color: "var(--text-primary)" }}>
                              {formatInr(selectedDraft.extraction.budget_inr)}
                            </strong>
                          </span>
                        </>
                      )}
                    </div>
                  </div>
                  <Link
                    to={`/leads/${selectedDraft.lead_id}`}
                    className="btn btn-sm"
                  >
                    Open Lead Detail
                  </Link>
                </div>
              </div>

              <ErrorBanner
                error={actionError}
                onDismiss={() => setActionError(null)}
                actionLabel={isStaleError ? "Reload Latest" : undefined}
                onAction={
                  isStaleError
                    ? () => void loadDraftDetail(selectedDraft.id)
                    : undefined
                }
              />

              {/* Side-by-Side Draft & Source Citations */}
              <div className="side-by-side">
                <div className="card">
                  <div className="panel-header">
                    <h2 className="panel-title">Reply Draft</h2>
                    <span className="mono tabular" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                      {selectedDraft.id.slice(0, 8)}
                    </span>
                  </div>
                  <div className="panel-body">
                    {mode === "edit" ? (
                      <>
                        <div className="responsibility-note">
                          Editing a draft makes you responsible for any changed claims. Re-verify supporting source excerpts before approving.
                        </div>
                        <textarea
                          className="textarea"
                          aria-label="Edit draft reply body"
                          rows={8}
                          value={editedBody}
                          onChange={(e) => setEditedBody(e.target.value)}
                        />
                        <div className="action-bar">
                          <button
                            type="button"
                            className="btn"
                            disabled={submitting}
                            onClick={() => {
                              setEditedBody(selectedDraft.body);
                              setMode("view");
                            }}
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            className="btn btn-primary"
                            disabled={submitting || !editedBody.trim()}
                            onClick={() => void handleReviewDecision("edit_approve")}
                          >
                            <Check size={14} />
                            <span>
                              {submitting ? "Saving…" : "Save & Approve"}
                            </span>
                          </button>
                        </div>
                      </>
                    ) : (
                      <>
                        <div className="draft-body-view">{selectedDraft.body}</div>

                        {mode === "reject" && (
                          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                            <label className="form-label" htmlFor="reject-reason-input">
                              Rejection Reason (required)
                            </label>
                            <textarea
                              id="reject-reason-input"
                              className="textarea"
                              rows={3}
                              placeholder="Explain why this draft is rejected (e.g. missing scope details or ungrounded claim)…"
                              value={rejectReason}
                              onChange={(e) => setRejectReason(e.target.value)}
                            />
                            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                              <button
                                type="button"
                                className="btn btn-sm"
                                disabled={submitting}
                                onClick={() => setMode("view")}
                              >
                                Cancel
                              </button>
                              <button
                                type="button"
                                className="btn btn-danger btn-sm"
                                disabled={submitting}
                                onClick={() => void handleReviewDecision("reject")}
                              >
                                {submitting ? "Rejecting…" : "Confirm Reject"}
                              </button>
                            </div>
                          </div>
                        )}

                        {selectedDraft.status === "pending" && mode === "view" && (
                          <div className="action-bar">
                            <div style={{ display: "flex", gap: 8 }}>
                              <button
                                type="button"
                                className="btn btn-danger"
                                disabled={submitting}
                                onClick={() => {
                                  setActionError(null);
                                  setMode("reject");
                                }}
                              >
                                <XCircle size={14} />
                                <span>Reject</span>
                              </button>
                              <button
                                type="button"
                                className="btn"
                                disabled={submitting}
                                onClick={() => {
                                  setActionError(null);
                                  setMode("edit");
                                }}
                              >
                                <Edit3 size={14} />
                                <span>Edit &amp; Approve</span>
                              </button>
                            </div>
                            <button
                              type="button"
                              className="btn btn-primary"
                              disabled={submitting}
                              onClick={() => void handleReviewDecision("approve")}
                            >
                              <Check size={14} />
                              <span>{submitting ? "Approving…" : "Approve"}</span>
                            </button>
                          </div>
                        )}

                        {selectedDraft.status === "approved" && (
                          <div className="action-bar">
                            <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                              Approved for simulated handoff (no external send).
                            </span>
                            <button
                              type="button"
                              className="btn btn-primary"
                              onClick={() => void handleExport()}
                            >
                              Export Approved Reply
                            </button>
                          </div>
                        )}
                      </>
                    )}

                    {exportResult && (
                      <div className="export-box">
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                          }}
                        >
                          <strong style={{ fontSize: 12.5 }}>
                            Simulated Outbound Handoff ({exportResult.handoff_mode})
                          </strong>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => void handleCopyExport()}
                          >
                            <Copy size={12} />
                            <span>{copied ? "Copied" : "Copy"}</span>
                          </button>
                        </div>
                        <div style={{ whiteSpace: "pre-wrap" }}>{exportResult.body}</div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Supporting Source Excerpts */}
                <div className="card">
                  <div className="panel-header">
                    <h2 className="panel-title">
                      Supporting Source Excerpts ({selectedDraft.citations.length})
                    </h2>
                  </div>
                  <div className="panel-body">
                    {selectedDraft.citations.length === 0 ? (
                      <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
                        No source excerpts cited (abstention or clarification draft).
                      </p>
                    ) : (
                      selectedDraft.citations.map((cit) => (
                        <div key={cit.chunk_id} className="citation-card">
                          <div className="citation-meta">
                            <strong>
                              {cit.title} (v{cit.version})
                            </strong>
                            <span className="mono">
                              {cit.page_number !== null ? `p.${cit.page_number}` : cit.source}
                            </span>
                          </div>
                          <p className="citation-excerpt">{cit.excerpt}</p>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>

              {/* Immutable Review Audit Trail */}
              <div className="card">
                <div className="panel-header">
                  <h2 className="panel-title">
                    Audit History ({selectedDraft.reviews.length})
                  </h2>
                </div>
                <div className="panel-body">
                  {selectedDraft.reviews.length === 0 ? (
                    <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
                      No review decisions recorded yet.
                    </p>
                  ) : (
                    selectedDraft.reviews.map((rev) => (
                      <div key={rev.id} className="audit-row">
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 8,
                            flexWrap: "wrap",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                            <StatusBadge
                              value={rev.decision === "reject" ? "rejected" : "approved"}
                              label={rev.decision}
                            />
                            <span className="mono" style={{ color: "var(--text-secondary)" }}>
                              reviewer {rev.reviewer_id.slice(0, 8)}
                            </span>
                          </div>
                          <span className="tabular" style={{ color: "var(--text-tertiary)" }}>
                            {formatTimestamp(rev.created_at)}
                          </span>
                        </div>
                        {rev.reason && (
                          <div>
                            <strong>Reason:</strong> {rev.reason}
                          </div>
                        )}
                        {rev.final_body && rev.final_body !== rev.original_body && (
                          <div style={{ display: "grid", gap: 4 }}>
                            <div style={{ color: "var(--text-secondary)" }}>
                              <strong>Original:</strong> {rev.original_body}
                            </div>
                            <div>
                              <strong>Final:</strong> {rev.final_body}
                            </div>
                          </div>
                        )}
                      </div>
                    ))
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
