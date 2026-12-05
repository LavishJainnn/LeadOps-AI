import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertTriangle, ChevronRight, Plus, RefreshCw, Search } from "lucide-react";
import {
  ApiError,
  documentsApi,
  draftsApi,
  ingestApi,
  leadsApi,
  normalizeUnknownError,
} from "../api/client";
import type {
  ChannelType,
  LeadEventSummary,
  LeadResponse,
  LeadStatus,
} from "../api/types";
import { ChannelSimulatorModal } from "../components/ChannelSimulatorModal";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { formatRelativeTime, formatTimestamp } from "../utils/format";
import "./InboxPage.css";

interface DashboardMetrics {
  totalLeads: number;
  reviewLeads: number;
  approvedLeads: number;
  pendingDrafts: number;
  activeDocs: number;
}

const PAGE_SIZE = 20;

export function InboxPage({ onWorkspaceChanged }: { onWorkspaceChanged: () => void }) {
  const navigate = useNavigate();

  const [leads, setLeads] = useState<LeadResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<ApiError | null>(null);

  const [statusFilter, setStatusFilter] = useState<LeadStatus | "">("");
  const [channelFilter, setChannelFilter] = useState<ChannelType | "">("");
  const [searchQuery, setSearchQuery] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");

  const [metrics, setMetrics] = useState<DashboardMetrics | null>(null);
  const [conflicts, setConflicts] = useState<LeadEventSummary[]>([]);
  const [simOpen, setSimOpen] = useState(false);

  const loadInboxData = useCallback(async () => {
    setLoading(true);
    setError(null);

    const isoFrom = dateFrom ? `${dateFrom}T00:00:00Z` : undefined;
    const isoTo = dateTo ? `${dateTo}T23:59:59Z` : undefined;

    try {
      const [
        leadsRes,
        allLeadsRes,
        reviewRes,
        approvedRes,
        pendingDraftsRes,
        activeDocsRes,
        conflictEventsRes,
      ] = await Promise.all([
        leadsApi.list({
          limit: PAGE_SIZE,
          offset,
          status: statusFilter,
          channel: channelFilter,
          q: searchQuery,
          date_from: isoFrom,
          date_to: isoTo,
        }),
        leadsApi.list({ limit: 1, offset: 0 }),
        leadsApi.list({ limit: 1, offset: 0, status: "review" }),
        leadsApi.list({ limit: 1, offset: 0, status: "approved" }),
        draftsApi.list({ limit: 1, offset: 0, status: "pending" }),
        documentsApi.list({ limit: 1, offset: 0, state: "active" }),
        ingestApi.listEvents({ limit: 10, offset: 0, identity_conflict: true }),
      ]);

      setLeads(leadsRes.items);
      setTotal(leadsRes.total);
      setMetrics({
        totalLeads: allLeadsRes.total,
        reviewLeads: reviewRes.total,
        approvedLeads: approvedRes.total,
        pendingDrafts: pendingDraftsRes.total,
        activeDocs: activeDocsRes.total,
      });
      setConflicts(conflictEventsRes.items);
    } catch (err) {
      setError(normalizeUnknownError(err));
    } finally {
      setLoading(false);
    }
  }, [offset, statusFilter, channelFilter, searchQuery, dateFrom, dateTo]);

  useEffect(() => {
    void loadInboxData();
  }, [loadInboxData]);

  const handleRefresh = () => {
    void loadInboxData();
    onWorkspaceChanged();
  };

  const resetFilters = () => {
    setStatusFilter("");
    setChannelFilter("");
    setSearchQuery("");
    setDateFrom("");
    setDateTo("");
    setOffset(0);
  };

  const hasFilters = Boolean(
    statusFilter || channelFilter || searchQuery.trim() || dateFrom || dateTo
  );

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Lead Inbox</h1>
          <p className="page-subtitle">
            Normalized multi-channel enquiries, conservative identity matching, and review readiness.
          </p>
        </div>
        <div className="page-actions">
          <button
            type="button"
            className="btn"
            onClick={handleRefresh}
            disabled={loading}
          >
            <RefreshCw size={14} strokeWidth={1.75} />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setSimOpen(true)}
          >
            <Plus size={14} strokeWidth={2} />
            <span>Simulate Enquiry</span>
          </button>
        </div>
      </header>

      <section className="summary-strip" aria-label="Workbench metrics">
        <div className="summary-cell">
          <span className="summary-label">Total Leads</span>
          <span className="summary-value">{metrics ? metrics.totalLeads : "—"}</span>
        </div>
        <div className="summary-cell">
          <span className="summary-label">In Review</span>
          <span className="summary-value">{metrics ? metrics.reviewLeads : "—"}</span>
        </div>
        <div className="summary-cell">
          <span className="summary-label">Approved</span>
          <span className="summary-value">{metrics ? metrics.approvedLeads : "—"}</span>
        </div>
        <div className="summary-cell">
          <span className="summary-label">Pending Drafts</span>
          <span className="summary-value">{metrics ? metrics.pendingDrafts : "—"}</span>
          <Link to="/review" className="summary-link">
            Open queue →
          </Link>
        </div>
        <div className="summary-cell">
          <span className="summary-label">Active Knowledge Docs</span>
          <span className="summary-value">{metrics ? metrics.activeDocs : "—"}</span>
          <Link to="/knowledge" className="summary-link">
            Manage corpus →
          </Link>
        </div>
      </section>

      {conflicts.length > 0 && (
        <section className="conflict-strip" aria-label="Identity conflict events">
          <div className="conflict-strip-header">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <AlertTriangle size={15} />
              <span>
                {conflicts.length} unresolved identity conflict{" "}
                {conflicts.length === 1 ? "event" : "events"} (unlinked, blocked from AI processing)
              </span>
            </span>
          </div>
          <div className="conflict-items">
            {conflicts.map((ev) => (
              <div key={ev.id} className="conflict-item">
                <div>
                  <StatusBadge value={ev.channel} />{" "}
                  <span className="mono" style={{ marginLeft: 6 }}>
                    {ev.external_id}
                  </span>{" "}
                  <span style={{ color: "var(--text-secondary)", marginLeft: 8 }}>
                    {ev.message.slice(0, 96)}
                    {ev.message.length > 96 ? "…" : ""}
                  </span>
                </div>
                <span className="mono tabular" style={{ color: "var(--text-tertiary)" }}>
                  {formatTimestamp(ev.occurred_at)}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}

      {error && (
        <div style={{ marginBottom: 16 }}>
          <ErrorBanner
            error={error}
            onDismiss={() => setError(null)}
            actionLabel="Retry"
            onAction={handleRefresh}
          />
        </div>
      )}

      <section className="card">
        <div className="toolbar">
          <div className="search-wrap">
            <Search size={14} className="search-icon" />
            <input
              type="search"
              className="input search-input"
              placeholder="Search name, email, phone, or company…"
              aria-label="Search leads"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setOffset(0);
              }}
            />
          </div>

          <div className="filter-group">
            <select
              className="select filter-select"
              aria-label="Filter by status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value as LeadStatus | "");
                setOffset(0);
              }}
            >
              <option value="">All statuses</option>
              <option value="new">New</option>
              <option value="review">In Review</option>
              <option value="approved">Approved</option>
              <option value="rejected">Rejected</option>
            </select>

            <select
              className="select filter-select"
              aria-label="Filter by channel"
              value={channelFilter}
              onChange={(e) => {
                setChannelFilter(e.target.value as ChannelType | "");
                setOffset(0);
              }}
            >
              <option value="">All channels</option>
              <option value="web">Web</option>
              <option value="email">Email</option>
              <option value="whatsapp">WhatsApp</option>
              <option value="csv">CSV</option>
            </select>

            <input
              type="date"
              className="input date-input"
              aria-label="Updated from date"
              value={dateFrom}
              onChange={(e) => {
                setDateFrom(e.target.value);
                setOffset(0);
              }}
            />
            <input
              type="date"
              className="input date-input"
              aria-label="Updated to date"
              value={dateTo}
              onChange={(e) => {
                setDateTo(e.target.value);
                setOffset(0);
              }}
            />

            {hasFilters && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={resetFilters}
              >
                Clear
              </button>
            )}
          </div>
        </div>

        <div className="table-wrap">
          {loading && leads.length === 0 ? (
            <div className="empty-state">
              <p className="empty-state-title">Loading leads…</p>
            </div>
          ) : leads.length === 0 ? (
            <div className="empty-state">
              <p className="empty-state-title">No leads match these filters</p>
              <p className="empty-state-desc">
                Simulate an inbound enquiry or clear your active filters to view records.
              </p>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Contact</th>
                  <th>Company</th>
                  <th>Contact Routes</th>
                  <th>Status</th>
                  <th>Updated</th>
                  <th style={{ width: 32 }} />
                </tr>
              </thead>
              <tbody>
                {leads.map((lead) => (
                  <tr
                    key={lead.id}
                    className="lead-row"
                    onClick={() => navigate(`/leads/${lead.id}`)}
                  >
                    <td>
                      <div className="lead-primary">
                        {lead.name || "Unnamed contact"}
                      </div>
                      <div className="lead-secondary mono">{lead.id.slice(0, 8)}</div>
                    </td>
                    <td>{lead.company || <span className="lead-secondary">—</span>}</td>
                    <td>
                      {lead.missing_contact ? (
                        <StatusBadge value="needs_info" label="Missing contact" />
                      ) : (
                        <div className="contact-stack">
                          {lead.email && <span>{lead.email}</span>}
                          {lead.phone && (
                            <span className="lead-secondary mono">{lead.phone}</span>
                          )}
                        </div>
                      )}
                    </td>
                    <td>
                      <StatusBadge value={lead.status} showDot />
                    </td>
                    <td className="tabular" title={formatTimestamp(lead.updated_at)}>
                      {formatRelativeTime(lead.updated_at)}
                    </td>
                    <td>
                      <ChevronRight size={15} color="var(--text-tertiary)" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div className="table-footer tabular">
          <span>
            Showing {leads.length === 0 ? 0 : offset + 1}–{offset + leads.length} of{" "}
            {total}
          </span>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              disabled={offset === 0 || loading}
              onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={offset + PAGE_SIZE >= total || loading}
              onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
            >
              Next
            </button>
          </div>
        </div>
      </section>

      <ChannelSimulatorModal
        open={simOpen}
        onClose={() => setSimOpen(false)}
        onIngested={handleRefresh}
      />
    </div>
  );
}
