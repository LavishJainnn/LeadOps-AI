import { useCallback, useEffect, useState, type FormEvent } from "react";
import { RefreshCw, Send, Upload } from "lucide-react";
import {
  ApiError,
  documentsApi,
  knowledgeApi,
  normalizeUnknownError,
} from "../api/client";
import type {
  DocumentResponse,
  DocumentState,
  KnowledgeAskResponse,
} from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { StatusBadge } from "../components/StatusBadge";
import { useActor } from "../context/ActorContext";
import { formatTimestamp, truncateHash } from "../utils/format";
import "./KnowledgePage.css";

export function KnowledgePage() {
  const { role } = useActor();

  const [docs, setDocs] = useState<DocumentResponse[]>([]);
  const [total, setTotal] = useState(0);
  const [stateFilter, setStateFilter] = useState<DocumentState | "">("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [docError, setDocError] = useState<ApiError | null>(null);

  const [showUpload, setShowUpload] = useState(false);
  const [title, setTitle] = useState("");
  const [source, setSource] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [mutatingDocId, setMutatingDocId] = useState<string | null>(null);

  const [question, setQuestion] = useState("");
  const [askSource, setAskSource] = useState("");
  const [asking, setAsking] = useState(false);
  const [askError, setAskError] = useState<ApiError | null>(null);
  const [askResult, setAskResult] = useState<KnowledgeAskResponse | null>(null);

  const loadDocuments = useCallback(async () => {
    setLoading(true);
    setDocError(null);
    try {
      const res = await documentsApi.list({
        limit: 50,
        offset: 0,
        state: stateFilter,
        source: sourceFilter,
      });
      setDocs(res.items);
      setTotal(res.total);
    } catch (err) {
      setDocError(normalizeUnknownError(err));
    } finally {
      setLoading(false);
    }
  }, [stateFilter, sourceFilter]);

  useEffect(() => {
    void loadDocuments();
  }, [loadDocuments]);

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    setDocError(null);
    if (!file) {
      setDocError(new ApiError(422, "MISSING_FILE", "Please select a PDF, TXT, or MD file."));
      return;
    }
    setUploading(true);
    try {
      await documentsApi.upload({
        file,
        title: title.trim(),
        source: source.trim(),
      });
      setTitle("");
      setSource("");
      setFile(null);
      setShowUpload(false);
      await loadDocuments();
    } catch (err) {
      setDocError(normalizeUnknownError(err));
    } finally {
      setUploading(false);
    }
  };

  const handleActivate = async (docId: string) => {
    setDocError(null);
    setMutatingDocId(docId);
    try {
      await documentsApi.activate(docId);
      await loadDocuments();
    } catch (err) {
      setDocError(normalizeUnknownError(err));
    } finally {
      setMutatingDocId(null);
    }
  };

  const handleRetire = async (docId: string) => {
    setDocError(null);
    setMutatingDocId(docId);
    try {
      await documentsApi.retire(docId);
      await loadDocuments();
    } catch (err) {
      setDocError(normalizeUnknownError(err));
    } finally {
      setMutatingDocId(null);
    }
  };

  const handleAsk = async (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setAsking(true);
    setAskError(null);
    try {
      const res = await knowledgeApi.ask({
        question: question.trim(),
        source: askSource.trim() || null,
      });
      setAskResult(res);
    } catch (err) {
      setAskError(normalizeUnknownError(err));
    } finally {
      setAsking(false);
    }
  };

  return (
    <div>
      <header className="page-header">
        <div>
          <h1 className="page-title">Knowledge Base</h1>
          <p className="page-subtitle">
            Upload, approve, and version service policies. Only <strong>active</strong> documents are searchable in RAG.
          </p>
        </div>
        <div className="page-actions">
          <button
            type="button"
            className="btn"
            onClick={() => void loadDocuments()}
            disabled={loading}
          >
            <RefreshCw size={14} />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setShowUpload((v) => !v)}
          >
            <Upload size={14} />
            <span>{showUpload ? "Close Upload" : "Upload Document"}</span>
          </button>
        </div>
      </header>

      <div className="kb-grid">
        {/* Corpus Management */}
        <section className="card">
          {showUpload && (
            <form className="upload-panel" onSubmit={handleUpload}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
                <strong style={{ fontSize: 13 }}>
                  Upload Policy Document (.pdf, .txt, .md · max 5 MB)
                </strong>
                {role !== "admin" && (
                  <span style={{ fontSize: 12, color: "var(--status-warning-fg)" }}>
                    Current role ({role}) is read-only; upload returns 403.
                  </span>
                )}
              </div>
              <div className="upload-grid">
                <div className="form-field">
                  <label className="form-label" htmlFor="kb-title">
                    Title
                  </label>
                  <input
                    id="kb-title"
                    className="input"
                    placeholder="e.g. CRM Discovery Policy"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    required
                  />
                </div>
                <div className="form-field">
                  <label className="form-label" htmlFor="kb-source">
                    Source Identifier
                  </label>
                  <input
                    id="kb-source"
                    className="input mono"
                    placeholder="e.g. policy://crm-discovery"
                    value={source}
                    onChange={(e) => setSource(e.target.value)}
                    required
                  />
                </div>
                <div className="form-field" style={{ gridColumn: "1 / -1" }}>
                  <label className="form-label" htmlFor="kb-file">
                    Document File
                  </label>
                  <input
                    id="kb-file"
                    type="file"
                    accept=".pdf,.txt,.md,.markdown"
                    className="input"
                    style={{ paddingTop: 4 }}
                    onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                  />
                </div>
              </div>
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 12 }}>
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={uploading}
                >
                  {uploading ? "Embedding & Saving…" : "Upload as Pending"}
                </button>
              </div>
            </form>
          )}

          {docError && (
            <div style={{ padding: "12px 14px 0" }}>
              <ErrorBanner error={docError} onDismiss={() => setDocError(null)} />
            </div>
          )}

          <div className="toolbar">
            <input
              type="search"
              className="input"
              style={{ flex: 1, minWidth: 180 }}
              placeholder="Filter by source URI…"
              aria-label="Filter documents by source"
              value={sourceFilter}
              onChange={(e) => setSourceFilter(e.target.value)}
            />
            <select
              className="select filter-select"
              aria-label="Filter documents by state"
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value as DocumentState | "")}
            >
              <option value="">All states</option>
              <option value="pending">Pending</option>
              <option value="active">Active</option>
              <option value="retired">Retired</option>
            </select>
          </div>

          <div className="table-wrap">
            {loading && docs.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-title">Loading knowledge documents…</p>
              </div>
            ) : docs.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-title">No knowledge documents found</p>
                <p className="empty-state-desc">
                  Upload a .pdf, .txt, or .md file as an Admin to begin indexing.
                </p>
              </div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Ver</th>
                    <th>State</th>
                    <th>Hash</th>
                    <th>Created</th>
                    <th style={{ textAlign: "right" }}>Lifecycle</th>
                  </tr>
                </thead>
                <tbody>
                  {docs.map((doc) => (
                    <tr key={doc.id}>
                      <td>
                        <div className="lead-primary">{doc.title}</div>
                        <div className="lead-secondary mono">{doc.source}</div>
                      </td>
                      <td className="mono tabular">v{doc.version}</td>
                      <td>
                        <StatusBadge value={doc.state} showDot />
                      </td>
                      <td className="mono">{truncateHash(doc.content_hash, 10)}</td>
                      <td className="tabular" style={{ fontSize: 12 }}>
                        {formatTimestamp(doc.created_at)}
                      </td>
                      <td style={{ textAlign: "right" }}>
                        <div style={{ display: "inline-flex", gap: 6 }}>
                          {doc.state === "pending" && (
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={mutatingDocId === doc.id}
                              onClick={() => void handleActivate(doc.id)}
                            >
                              Activate
                            </button>
                          )}
                          {doc.state !== "retired" && (
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={mutatingDocId === doc.id}
                              onClick={() => void handleRetire(doc.id)}
                            >
                              Retire
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="table-footer tabular">
            <span>{total} total documents</span>
            <span>Actor role: {role}</span>
          </div>
        </section>

        {/* Grounded Q&A */}
        <section className="card">
          <div className="panel-header">
            <h2 className="panel-title">Grounded Knowledge Q&amp;A</h2>
          </div>
          <form className="ask-panel" onSubmit={handleAsk}>
            <div className="form-field">
              <label className="form-label" htmlFor="kb-ask-question">
                Ask about approved services or policies
              </label>
              <textarea
                id="kb-ask-question"
                className="textarea"
                rows={3}
                placeholder="e.g. What does CRM discovery cover? (or ask for an exact price to test abstention)"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                required
              />
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="kb-ask-source">
                Optional Source Filter
              </label>
              <input
                id="kb-ask-source"
                className="input mono"
                placeholder="e.g. synthetic://KB01"
                value={askSource}
                onChange={(e) => setAskSource(e.target.value)}
              />
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end" }}>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={asking || !question.trim()}
              >
                <Send size={13} />
                <span>{asking ? "Searching…" : "Ask Assistant"}</span>
              </button>
            </div>

            <ErrorBanner error={askError} onDismiss={() => setAskError(null)} />

            {askResult && (
              <div
                className={`answer-card ${askResult.abstained ? "abstained" : ""}`}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <strong style={{ fontSize: 12.5 }}>
                    {askResult.abstained ? "Abstained (No Approved Evidence)" : "Grounded Answer"}
                  </strong>
                  <StatusBadge
                    value={askResult.abstained ? "abstained" : "approved"}
                    label={askResult.abstained ? "Abstained" : `${askResult.citations.length} cited`}
                  />
                </div>
                <p style={{ margin: 0, fontSize: 13.5, lineHeight: 1.55 }}>
                  {askResult.answer}
                </p>

                {askResult.citations.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    <div className="form-label">Verified Citations</div>
                    {askResult.citations.map((cit) => (
                      <div key={cit.chunk_id} className="citation-card">
                        <div className="citation-meta">
                          <strong>
                            {cit.title} (v{cit.version})
                          </strong>
                          <span className="mono tabular">
                            {cit.page_number !== null ? `p.${cit.page_number} · ` : ""}
                            {cit.similarity !== null
                              ? `sim ${cit.similarity.toFixed(2)}`
                              : ""}
                          </span>
                        </div>
                        <p className="citation-excerpt">{cit.excerpt}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </form>
        </section>
      </div>
    </div>
  );
}
