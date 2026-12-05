import { useState, type FormEvent } from "react";
import { Upload, X } from "lucide-react";
import { ApiError, ingestApi, normalizeUnknownError } from "../api/client";
import type {
  ChannelType,
  CsvImportResponse,
  IngestResponse,
} from "../api/types";
import { ErrorBanner } from "./ErrorBanner";
import { StatusBadge } from "./StatusBadge";
import "./ChannelSimulatorModal.css";

interface ChannelSimulatorModalProps {
  open: boolean;
  onClose: () => void;
  onIngested: () => void;
}

type SimulatorTab = ChannelType | "csv_file";

function buildDefaultTimestamp(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
}

function defaultId(prefix: string): string {
  return `${prefix}-${Math.floor(1000 + Math.random() * 9000)}`;
}

export function ChannelSimulatorModal({
  open,
  onClose,
  onIngested,
}: ChannelSimulatorModalProps) {
  const [tab, setTab] = useState<SimulatorTab>("web");
  const [externalId, setExternalId] = useState(() => defaultId("W"));
  const [name, setName] = useState("Aarav Mehta");
  const [email, setEmail] = useState("aarav@example.com");
  const [phone, setPhone] = useState("+919876543210");
  const [company, setCompany] = useState("Northstar Labs");
  const [subject, setSubject] = useState("CRM Automation Enquiry");
  const [message, setMessage] = useState(
    "Need CRM automation and lead intake workflow for 80 leads per week."
  );
  const [occurredAt, setOccurredAt] = useState(buildDefaultTimestamp);
  const [csvFile, setCsvFile] = useState<File | null>(null);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [ingestResult, setIngestResult] = useState<IngestResponse | null>(null);
  const [csvResult, setCsvResult] = useState<CsvImportResponse | null>(null);

  if (!open) return null;

  const switchTab = (next: SimulatorTab) => {
    setTab(next);
    setError(null);
    setIngestResult(null);
    setCsvResult(null);
    if (next === "web") setExternalId(defaultId("W"));
    if (next === "email") setExternalId(defaultId("E"));
    if (next === "whatsapp") setExternalId(defaultId("M"));
    if (next === "csv") setExternalId(defaultId("C"));
  };

  const buildPayload = (channel: ChannelType): Record<string, unknown> => {
    const cleanOpt = (val: string) => (val.trim() ? val.trim() : null);
    if (channel === "web") {
      return {
        submission_id: externalId.trim(),
        name: cleanOpt(name),
        email: cleanOpt(email),
        phone: cleanOpt(phone),
        company: cleanOpt(company),
        message,
        submitted_at: occurredAt.trim(),
      };
    }
    if (channel === "email") {
      return {
        message_id: externalId.trim(),
        from_email: cleanOpt(email),
        from_name: cleanOpt(name),
        subject: cleanOpt(subject),
        body: message,
        received_at: occurredAt.trim(),
      };
    }
    if (channel === "whatsapp") {
      return {
        message_id: externalId.trim(),
        sender_phone: cleanOpt(phone),
        profile_name: cleanOpt(name),
        text: message,
        timestamp: occurredAt.trim(),
      };
    }
    return {
      row_id: externalId.trim(),
      name: cleanOpt(name),
      email: cleanOpt(email),
      phone: cleanOpt(phone),
      company: cleanOpt(company),
      enquiry: message,
      created_at: occurredAt.trim(),
    };
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setIngestResult(null);
    setCsvResult(null);
    setSubmitting(true);

    try {
      if (tab === "csv_file") {
        if (!csvFile) {
          setError(new ApiError(422, "MISSING_FILE", "Please select a .csv file to import."));
          setSubmitting(false);
          return;
        }
        const res = await ingestApi.importCsv(csvFile);
        setCsvResult(res);
        onIngested();
      } else {
        const res = await ingestApi.ingestChannel(tab, buildPayload(tab));
        setIngestResult(res);
        onIngested();
      }
    } catch (err) {
      setError(normalizeUnknownError(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="sim-drawer-title"
    >
      <div className="drawer">
        <div className="drawer-header">
          <div>
            <h2 id="sim-drawer-title" className="drawer-title">
              Simulate Channel Intake
            </h2>
            <p className="drawer-subtitle">
              Test normalization, idempotent replay, identity linking, or bulk CSV import.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            aria-label="Close simulator"
            onClick={onClose}
          >
            <X size={16} />
          </button>
        </div>

        <div className="drawer-tabs" role="tablist">
          {(
            [
              ["web", "Web Form"],
              ["email", "Email"],
              ["whatsapp", "WhatsApp"],
              ["csv", "CSV Row"],
              ["csv_file", "CSV File"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={tab === key}
              className={`drawer-tab ${tab === key ? "active" : ""}`}
              onClick={() => switchTab(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <form className="drawer-body" onSubmit={handleSubmit}>
          <ErrorBanner error={error} onDismiss={() => setError(null)} />

          {tab === "csv_file" ? (
            <>
              <div className="form-field">
                <label className="form-label" htmlFor="csv-upload-input">
                  CSV File (required columns: row_id, enquiry, created_at)
                </label>
                <input
                  id="csv-upload-input"
                  type="file"
                  accept=".csv,text/csv"
                  className="input"
                  style={{ paddingTop: 4 }}
                  onChange={(e) => setCsvFile(e.target.files?.[0] ?? null)}
                />
              </div>
              <p className="drawer-subtitle">
                Allowed optional columns: <span className="mono">name, email, phone, company</span>.
              </p>
            </>
          ) : (
            <div className="form-grid">
              <div className="form-field">
                <label className="form-label" htmlFor="sim-ext-id">
                  {tab === "web"
                    ? "Submission ID"
                    : tab === "csv"
                    ? "Row ID"
                    : "Message ID"}
                </label>
                <input
                  id="sim-ext-id"
                  className="input mono"
                  value={externalId}
                  onChange={(e) => setExternalId(e.target.value)}
                  required
                />
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="sim-occurred-at">
                  Timestamp (UTC ISO-8601)
                </label>
                <input
                  id="sim-occurred-at"
                  className="input mono"
                  value={occurredAt}
                  onChange={(e) => setOccurredAt(e.target.value)}
                  required
                />
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="sim-name">
                  Contact Name
                </label>
                <input
                  id="sim-name"
                  className="input"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </div>

              {tab !== "whatsapp" && (
                <div className="form-field">
                  <label className="form-label" htmlFor="sim-email">
                    Email
                  </label>
                  <input
                    id="sim-email"
                    className="input"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="demo@example.com"
                  />
                </div>
              )}

              {tab !== "email" && (
                <div className="form-field">
                  <label className="form-label" htmlFor="sim-phone">
                    Phone (E.164)
                  </label>
                  <input
                    id="sim-phone"
                    className="input mono"
                    value={phone}
                    onChange={(e) => setPhone(e.target.value)}
                    placeholder="+919876543210"
                  />
                </div>
              )}

              {(tab === "web" || tab === "csv") && (
                <div className="form-field">
                  <label className="form-label" htmlFor="sim-company">
                    Company
                  </label>
                  <input
                    id="sim-company"
                    className="input"
                    value={company}
                    onChange={(e) => setCompany(e.target.value)}
                  />
                </div>
              )}

              {tab === "email" && (
                <div className="form-field full">
                  <label className="form-label" htmlFor="sim-subject">
                    Email Subject
                  </label>
                  <input
                    id="sim-subject"
                    className="input"
                    value={subject}
                    onChange={(e) => setSubject(e.target.value)}
                  />
                </div>
              )}

              <div className="form-field full">
                <label className="form-label" htmlFor="sim-message">
                  {tab === "csv" ? "Enquiry" : "Message"}
                </label>
                <textarea
                  id="sim-message"
                  className="textarea"
                  rows={4}
                  value={message}
                  onChange={(e) => setMessage(e.target.value)}
                  required
                />
              </div>
            </div>
          )}

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button type="button" className="btn" onClick={onClose}>
              Close
            </button>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting}
            >
              {tab === "csv_file" && <Upload size={14} />}
              <span>
                {submitting
                  ? "Submitting…"
                  : tab === "csv_file"
                  ? "Import CSV"
                  : "Send Fixture"}
              </span>
            </button>
          </div>

          {ingestResult && (
            <div className="sim-result-box">
              <strong>
                {ingestResult.duplicate
                  ? "200 OK — Idempotent Duplicate Replay"
                  : "201 Created — Event Ingested"}
              </strong>
              <div className="sim-result-meta">
                <span>
                  Event: <span className="mono">{ingestResult.event_id}</span>
                </span>
                <span>
                  Lead:{" "}
                  <span className="mono">
                    {ingestResult.lead_id ?? "unlinked (conflict)"}
                  </span>
                </span>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {ingestResult.identity_conflict && (
                  <StatusBadge value="conflict" showDot />
                )}
                {ingestResult.missing_contact && (
                  <StatusBadge value="needs_info" label="Missing Contact" />
                )}
              </div>
            </div>
          )}

          {csvResult && (
            <div className="sim-result-box">
              <strong>
                Imported {csvResult.filename} ({csvResult.total_rows} rows)
              </strong>
              <div className="sim-result-meta tabular">
                <span>Created: {csvResult.created_count}</span>
                <span>Duplicate: {csvResult.duplicate_count}</span>
                <span>Conflict: {csvResult.conflict_count}</span>
                <span>Errors: {csvResult.error_count}</span>
              </div>
              <div className="csv-results-list">
                {csvResult.results.map((r) => (
                  <div key={r.row_number} className="csv-row-item">
                    <span>
                      Row {r.row_number} ({r.row_id ?? "no row_id"})
                    </span>
                    <span className="mono">
                      HTTP {r.status} · {r.outcome}
                      {r.error_code ? ` (${r.error_code})` : ""}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
