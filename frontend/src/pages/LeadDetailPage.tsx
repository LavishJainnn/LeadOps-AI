import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Copy, Play, RefreshCw } from "lucide-react";
import {
  ApiError,
  draftsApi,
  leadsApi,
  normalizeUnknownError,
  runsApi,
} from "../api/client";
import type {
  DraftExportResponse,
  LeadDetailResponse,
  LeadStatus,
} from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { formatInr, formatTimestamp } from "../utils/format";
import "./LeadDetailPage.css";

export function LeadDetailPage({
  onWorkspaceChanged,
}: {
  onWorkspaceChanged: () => void;
}) {
  const { leadId = "" } = useParams<{ leadId: string }>();

  const [lead, setLead] = useState<LeadDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);

  const [processingEventId, setProcessingEventId] = useState<string | null>(null);
  const [processError, setProcessError] = useState<ApiError | null>(null);
  const [processNotice, setProcessNotice] = useState<string | null>(null);

  const [editing, setEditing] = useState(false);
  const [editName, setEditName] = useState("");
  const [editEmail, setEditEmail] = useState("");
  const [editPhone, setEditPhone] = useState("");
  const [editCompany, setEditCompany] = useState("");
  const [editStatus, setEditStatus] = useState<LeadStatus>("new");
  const [savingEdit, setSavingEdit] = useState(false);

  const [exportedDraft, setExportedDraft] = useState<DraftExportResponse | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const loadLead = useCallback(async () => {
    if (!leadId) return;
    setLoading(true);
    setError(null);
    try {
      const data = await leadsApi.getDetail(leadId);
      setLead(data);
      setEditName(data.name ?? "");
      setEditEmail(data.email ?? "");
      setEditPhone(data.phone ?? "");
      setEditCompany(data.company ?? "");
      setEditStatus(data.status);
    } catch (err) {
      setError(normalizeUnknownError(err));
    } finally {
      setLoading(false);
    }
  }, [leadId]);

  useEffect(() => {
    void loadLead();
  }, [loadLead]);

  const handleProcessEvent = async (eventId: string) => {
    setProcessingEventId(eventId);
    setProcessError(null);
    setProcessNotice(null);
    try {
      const res = await runsApi.processEvent(eventId);
      setProcessNotice(
        `Run ${res.run.state} (${res.run.latency_ms ?? 0} ms) · Draft ${res.draft.id.slice(0, 8)} queued for review${
          res.abstained ? " (abstained)" : ""
        }.`
      );
      await loadLead();
      onWorkspaceChanged();
    } catch (err) {
      setProcessError(normalizeUnknownError(err));
      await loadLead();
    } finally {
      setProcessingEventId(null);
    }
  };

  const handleSaveEdit = async (e: FormEvent) => {
    e.preventDefault();
    if (!lead) return;
    setSavingEdit(true);
    setProcessError(null);
    try {
      await leadsApi.update(lead.id, {
        name: editName.trim() || null,
        email: editEmail.trim() || null,
        phone: editPhone.trim() || null,
        company: editCompany.trim() || null,
        status: editStatus,
      });
      setEditing(false);
      await loadLead();
      onWorkspaceChanged();
    } catch (err) {
      setProcessError(normalizeUnknownError(err));
    } finally {
      setSavingEdit(false);
    }
  };

  const handleExport = async (draftId: string) => {
    setProcessError(null);
    try {
      const res = await draftsApi.exportApproved(draftId);
      setExportedDraft(res);
    } catch (err) {
      setProcessError(normalizeUnknownError(err));
    }
  };

  const handleCopy = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard API unavailable in non-HTTPS/headless tests
    }
  };

  if (loading && !lead) {
    return (
      <div className="card empty-state">
        <p className="empty-state-title">Loading lead record…</p>
      </div>
    );
  }

  if (error && !lead) {
    return (
      <div>
        <Link to="/" className="breadcrumb">
          <ArrowLeft size={14} />
          <span>Back to Lead Inbox</span>
        </Link>
        <ErrorBanner
          error={error}
          actionLabel="Retry"
          onAction={() => void loadLead()}
        />
      </div>
    );
  }

  if (!lead) return null;

  const latestRun = lead.latest_run;
  const extraction = lead.latest_extraction;

  return (
    <div>
      <Link to="/" className="breadcrumb">
        <ArrowLeft size={14} />
        <span>Lead Inbox</span>
      </Link>

      <section className="card detail-header-card">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h1 className="page-title">{lead.name || "Unnamed Contact"}</h1>
            <StatusBadge value={lead.status} showDot />
            {lead.latest_qualification && (
              <StatusBadge value={lead.latest_qualification} />
            )}
            {lead.missing_contact && (
              <StatusBadge value="needs_info" label="Missing contact route" />
            )}
          </div>
          <div className="detail-meta-row">
            <span>{lead.company || "No company"}</span>
            <span>·</span>
            <span>{lead.email || "No email"}</span>
            <span>·</span>
            <span className="mono">{lead.phone || "No phone"}</span>
            <span>·</span>
            <span className="mono">ID {lead.id.slice(0, 8)}</span>
          </div>
        </div>

        <div className="page-actions">
          <button
            type="button"
            className="btn"
            onClick={() => setEditing((v) => !v)}
          >
            {editing ? "Cancel Edit" : "Edit Lead"}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => void loadLead()}
            disabled={loading}
          >
            <RefreshCw size={14} />
            <span>Refresh</span>
          </button>
        </div>
      </section>

      {editing && (
        <section className="card" style={{ padding: 16, marginBottom: 18 }}>
          <form onSubmit={handleSaveEdit}>
            <div className="form-grid">
              <div className="form-field">
                <label className="form-label" htmlFor="edit-lead-name">
                  Name
                </label>
                <input
                  id="edit-lead-name"
                  className="input"
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="edit-lead-company">
                  Company
                </label>
                <input
                  id="edit-lead-company"
                  className="input"
                  value={editCompany}
                  onChange={(e) => setEditCompany(e.target.value)}
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="edit-lead-email">
                  Email
                </label>
                <input
                  id="edit-lead-email"
                  className="input"
                  value={editEmail}
                  onChange={(e) => setEditEmail(e.target.value)}
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="edit-lead-phone">
                  Phone (E.164)
                </label>
                <input
                  id="edit-lead-phone"
                  className="input mono"
                  value={editPhone}
                  onChange={(e) => setEditPhone(e.target.value)}
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="edit-lead-status">
                  Status
                </label>
                <select
                  id="edit-lead-status"
                  className="select"
                  value={editStatus}
                  onChange={(e) => setEditStatus(e.target.value as LeadStatus)}
                >
                  <option value="new">New</option>
                  <option value="review">In Review</option>
                  <option value="approved">Approved</option>
                  <option value="rejected">Rejected</option>
                </select>
              </div>
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 12 }}>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={savingEdit}
              >
                {savingEdit ? "Saving…" : "Save Changes"}
              </button>
            </div>
          </form>
        </section>
      )}

      {processError && (
        <div style={{ marginBottom: 16 }}>
          <ErrorBanner
            error={processError}
            onDismiss={() => setProcessError(null)}
          />
        </div>
      )}

      {processNotice && (
        <div
          className="card"
          style={{
            padding: "10px 14px",
            marginBottom: 16,
            borderColor: "rgba(27, 110, 50, 0.22)",
            background: "var(--status-success-bg)",
            color: "var(--status-success-fg)",
            fontSize: 13,
          }}
        >
          {processNotice}
        </div>
      )}

      <div className="detail-grid">
        {/* Left: Inbound Events */}
        <section className="card">
          <div className="panel-header">
            <h2 className="panel-title">
              Inbound Events ({lead.events.length})
            </h2>
          </div>
          <div className="panel-body">
            {lead.events.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-title">No inbound events yet</p>
                <p className="empty-state-desc">
                  This lead was created directly without a channel payload.
                </p>
              </div>
            ) : (
              lead.events.map((ev) => {
                const isRunningThis = processingEventId === ev.id;
                return (
                  <article key={ev.id} className="event-card">
                    <div className="event-card-top">
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        <StatusBadge value={ev.channel} />
                        <span className="mono" style={{ color: "var(--text-secondary)" }}>
                          {ev.external_id}
                        </span>
                        {ev.identity_conflict && (
                          <StatusBadge value="conflict" showDot />
                        )}
                      </div>

                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <span
                          className="tabular"
                          style={{ fontSize: 12, color: "var(--text-tertiary)" }}
                        >
                          {formatTimestamp(ev.occurred_at)}
                        </span>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          disabled={processingEventId !== null}
                          onClick={() => void handleProcessEvent(ev.id)}
                        >
                          <Play size={12} />
                          <span>
                            {isRunningThis
                              ? "Processing…"
                              : lead.latest_drafts.length > 0 || latestRun
                              ? "Process / Retry"
                              : "Process"}
                          </span>
                        </button>
                      </div>
                    </div>

                    {ev.subject && (
                      <div className="event-subject">Subject: {ev.subject}</div>
                    )}

                    <div className="untrusted-label">
                      Normalized Inbound Message (Untrusted Data)
                    </div>
                    <div className="untrusted-message">{ev.message}</div>
                  </article>
                );
              })
            )}
          </div>
        </section>

        {/* Right: Run Diagnostics, Extraction, Drafts */}
        <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
          <section className="card">
            <div className="panel-header">
              <h2 className="panel-title">Latest Processing Run</h2>
              {latestRun && <StatusBadge value={latestRun.state} showDot />}
            </div>
            <div className="panel-body">
              {!latestRun ? (
                <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
                  No AI run has been executed yet. Click <strong>Process</strong> on an event to extract requirements and draft a grounded reply.
                </p>
              ) : (
                <>
                  <div className="kv-grid">
                    <span className="kv-key">Run ID</span>
                    <span className="kv-val mono">{latestRun.id.slice(0, 12)}</span>
                    <span className="kv-key">Model</span>
                    <span className="kv-val mono">{latestRun.model}</span>
                    <span className="kv-key">Prompt</span>
                    <span className="kv-val mono">{latestRun.prompt_version}</span>
                    <span className="kv-key">Latency</span>
                    <span className="kv-val tabular">
                      {latestRun.latency_ms !== null ? `${latestRun.latency_ms} ms` : "—"}
                    </span>
                    <span className="kv-key">Finished</span>
                    <span className="kv-val tabular">
                      {formatTimestamp(latestRun.finished_at)}
                    </span>
                  </div>
                  {latestRun.state === "failed" && (
                    <ErrorBanner
                      error={
                        new ApiError(
                          500,
                          latestRun.error_code || "RUN_FAILED",
                          "The latest processing run failed. Earlier approved or pending drafts were retained."
                        )
                      }
                    />
                  )}
                </>
              )}
            </div>
          </section>

          <section className="card">
            <div className="panel-header">
              <h2 className="panel-title">Structured Extraction</h2>
              {extraction && <StatusBadge value={extraction.qualification} />}
            </div>
            <div className="panel-body">
              {!extraction ? (
                <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
                  No validated extraction available yet.
                </p>
              ) : (
                <>
                  <div className="kv-grid">
                    <span className="kv-key">Category</span>
                    <span className="kv-val" style={{ textTransform: "capitalize" }}>
                      {extraction.category}
                    </span>
                    <span className="kv-key">Budget (INR)</span>
                    <span className="kv-val tabular">
                      {formatInr(extraction.budget_inr)}
                    </span>
                    <span className="kv-key">Urgency</span>
                    <span className="kv-val" style={{ textTransform: "capitalize" }}>
                      {extraction.urgency ?? "Not stated"}
                    </span>
                  </div>

                  <div>
                    <div className="form-label" style={{ marginBottom: 6 }}>
                      Explicit Requirements
                    </div>
                    {extraction.requirements.length === 0 ? (
                      <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                        None stated
                      </span>
                    ) : (
                      <div className="chip-list">
                        {extraction.requirements.map((req, i) => (
                          <span key={i} className="chip">
                            {req}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <div className="form-label" style={{ marginBottom: 6 }}>
                      Verbatim Evidence Quotes
                    </div>
                    {extraction.evidence_quotes.length === 0 ? (
                      <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                        No quotes extracted
                      </span>
                    ) : (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                        {extraction.evidence_quotes.map((q, i) => (
                          <div key={i} className="quote-box">
                            “{q}”
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>
          </section>

          <section className="card">
            <div className="panel-header">
              <h2 className="panel-title">
                Draft Replies ({lead.latest_drafts.length})
              </h2>
              <Link to="/review" style={{ fontSize: 12.5 }}>
                Open Review Queue →
              </Link>
            </div>
            <div className="panel-body">
              {lead.latest_drafts.length === 0 ? (
                <p style={{ margin: 0, fontSize: 13, color: "var(--text-secondary)" }}>
                  No draft replies generated for this lead yet.
                </p>
              ) : (
                lead.latest_drafts.map((draft) => (
                  <div key={draft.id} className="draft-summary-card">
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <StatusBadge value={draft.status} showDot />
                        <span className="mono tabular" style={{ color: "var(--text-secondary)" }}>
                          rev {draft.revision}
                        </span>
                      </div>
                      <div style={{ display: "flex", gap: 6 }}>
                        <Link
                          to={`/review?draftId=${draft.id}`}
                          className="btn btn-sm"
                        >
                          Review
                        </Link>
                        {draft.status === "approved" && (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => void handleExport(draft.id)}
                          >
                            Export Reply
                          </button>
                        )}
                      </div>
                    </div>
                    <p style={{ margin: 0, fontSize: 13, whiteSpace: "pre-wrap" }}>
                      {draft.body}
                    </p>
                  </div>
                ))
              )}

              {exportedDraft && (
                <div className="export-box">
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                    }}
                  >
                    <strong style={{ fontSize: 12.5 }}>
                      Simulated Outbound Handoff ({exportedDraft.handoff_mode})
                    </strong>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        void handleCopy(exportedDraft.body, exportedDraft.draft_id)
                      }
                    >
                      <Copy size={12} />
                      <span>
                        {copiedId === exportedDraft.draft_id ? "Copied" : "Copy"}
                      </span>
                    </button>
                  </div>
                  <div style={{ whiteSpace: "pre-wrap" }}>{exportedDraft.body}</div>
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
