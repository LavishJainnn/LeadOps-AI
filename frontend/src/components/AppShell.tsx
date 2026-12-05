import { useEffect, useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { BookOpen, CheckSquare, Inbox } from "lucide-react";
import { draftsApi, healthApi } from "../api/client";
import { useActor } from "../context/ActorContext";
import "./AppShell.css";

interface AppShellProps {
  children: ReactNode;
  refreshSignal?: number;
}

export function AppShell({ children, refreshSignal = 0 }: AppShellProps) {
  const { role, setRole } = useActor();
  const [health, setHealth] = useState<"checking" | "ok" | "down">("checking");
  const [pendingDraftsCount, setPendingDraftsCount] = useState<number | null>(null);

  useEffect(() => {
    let active = true;

    healthApi
      .check()
      .then((res) => {
        if (active) setHealth(res.status === "ok" ? "ok" : "down");
      })
      .catch(() => {
        if (active) setHealth("down");
      });

    draftsApi
      .list({ limit: 1, offset: 0, status: "pending" })
      .then((res) => {
        if (active) setPendingDraftsCount(res.total);
      })
      .catch(() => {
        if (active) setPendingDraftsCount(null);
      });

    return () => {
      active = false;
    };
  }, [refreshSignal]);

  return (
    <div className="shell">
      <aside className="sidebar" aria-label="Workbench navigation">
        <div>
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              LO
            </div>
            <div>
              <div className="brand-title">LeadOps</div>
              <div className="brand-subtitle">Sales Workbench</div>
            </div>
          </div>

          <div className="nav-section-label">Workspace</div>
          <nav className="nav-list">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              <span className="nav-link-inner">
                <Inbox size={15} strokeWidth={1.75} />
                <span>Lead Inbox</span>
              </span>
            </NavLink>

            <NavLink
              to="/review"
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              <span className="nav-link-inner">
                <CheckSquare size={15} strokeWidth={1.75} />
                <span>Review Queue</span>
              </span>
              {pendingDraftsCount !== null && pendingDraftsCount > 0 && (
                <span className="nav-count">{pendingDraftsCount}</span>
              )}
            </NavLink>

            <NavLink
              to="/knowledge"
              className={({ isActive }) =>
                `nav-link ${isActive ? "active" : ""}`
              }
            >
              <span className="nav-link-inner">
                <BookOpen size={15} strokeWidth={1.75} />
                <span>Knowledge Base</span>
              </span>
            </NavLink>
          </nav>
        </div>

        <div className="sidebar-footer">
          <div>
            <div className="role-block-label">
              <span>Active Role</span>
              <span className="mono">{role}</span>
            </div>
            <div className="segmented" role="group" aria-label="Actor role">
              <button
                type="button"
                className={`segmented-btn ${role === "admin" ? "active" : ""}`}
                onClick={() => setRole("admin")}
              >
                Admin
              </button>
              <button
                type="button"
                className={`segmented-btn ${role === "reviewer" ? "active" : ""}`}
                onClick={() => setRole("reviewer")}
              >
                Reviewer
              </button>
            </div>
          </div>

          <div className="health-pill" title="Backend API liveness">
            <span className={`health-dot ${health}`} aria-hidden="true" />
            <span>
              {health === "ok"
                ? "API connected"
                : health === "down"
                ? "API unreachable"
                : "Checking API…"}
            </span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <main className="main-content">{children}</main>
      </div>
    </div>
  );
}
