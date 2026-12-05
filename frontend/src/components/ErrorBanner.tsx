import { AlertCircle, X } from "lucide-react";
import { ApiError } from "../api/client";
import "./ErrorBanner.css";

interface ErrorBannerProps {
  error: ApiError | string | null;
  onDismiss?: () => void;
  actionLabel?: string;
  onAction?: () => void;
}

export function ErrorBanner({
  error,
  onDismiss,
  actionLabel,
  onAction,
}: ErrorBannerProps) {
  if (!error) return null;

  const isApi = error instanceof ApiError;
  const code = isApi ? error.code : "ERROR";
  const status = isApi && error.status > 0 ? `HTTP ${error.status}` : null;
  const message = isApi ? error.message : error;
  const fieldErrors = isApi ? error.fieldErrors : [];

  return (
    <div className="error-banner" role="alert">
      <div className="error-banner-body">
        <AlertCircle size={16} strokeWidth={1.75} className="error-banner-icon" />
        <div className="error-banner-content">
          <div className="error-banner-header">
            <span className="error-banner-code">{code}</span>
            {status && <span className="error-banner-status">{status}</span>}
          </div>
          <p className="error-banner-message">{message}</p>
          {fieldErrors.length > 0 && (
            <ul className="error-banner-fields">
              {fieldErrors.map((fe, idx) => (
                <li key={`${fe.field}-${idx}`}>
                  <span className="mono">{fe.field}</span>: {fe.message}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="error-banner-actions">
        {actionLabel && onAction && (
          <button type="button" className="btn btn-sm" onClick={onAction}>
            {actionLabel}
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            aria-label="Dismiss error"
            onClick={onDismiss}
          >
            <X size={14} strokeWidth={1.75} />
          </button>
        )}
      </div>
    </div>
  );
}
