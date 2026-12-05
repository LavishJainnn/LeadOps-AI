import "./StatusBadge.css";

type Tone = "success" | "warning" | "danger" | "info" | "neutral";

const TONE_MAP: Record<string, Tone> = {
  // Lead status
  new: "info",
  review: "warning",
  approved: "success",
  rejected: "danger",
  // Draft status
  pending: "warning",
  superseded: "neutral",
  // Document state
  active: "success",
  retired: "neutral",
  // Run state
  running: "info",
  succeeded: "success",
  failed: "danger",
  // Qualification
  ready: "success",
  needs_info: "warning",
  out_of_scope: "neutral",
  // Channels
  web: "info",
  email: "neutral",
  whatsapp: "success",
  csv: "neutral",
  // Alerts
  conflict: "danger",
  abstained: "warning",
};

const LABEL_MAP: Record<string, string> = {
  new: "New",
  review: "In Review",
  approved: "Approved",
  rejected: "Rejected",
  pending: "Pending",
  superseded: "Superseded",
  active: "Active",
  retired: "Retired",
  running: "Running",
  succeeded: "Succeeded",
  failed: "Failed",
  ready: "Ready",
  needs_info: "Needs Info",
  out_of_scope: "Out of Scope",
  web: "Web",
  email: "Email",
  whatsapp: "WhatsApp",
  csv: "CSV",
  conflict: "Identity Conflict",
  abstained: "Abstained",
};

export function StatusBadge({
  value,
  label,
  tone,
  showDot = false,
}: {
  value: string;
  label?: string;
  tone?: Tone;
  showDot?: boolean;
}) {
  const resolvedTone = tone ?? TONE_MAP[value] ?? "neutral";
  const resolvedLabel = label ?? LABEL_MAP[value] ?? value;

  return (
    <span className={`badge tone-${resolvedTone}`}>
      {showDot && <span className="badge-dot" aria-hidden="true" />}
      {resolvedLabel}
    </span>
  );
}
