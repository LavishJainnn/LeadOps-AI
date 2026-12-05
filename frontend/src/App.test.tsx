import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("LeadOps AI Workbench screens", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("renders Dashboard metrics, Lead Inbox rows, and conflict event alert", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation((input) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/leads?limit=20")) {
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                id: "11111111-1111-1111-1111-111111111111",
                name: "Ananya Rao",
                email: "ananya@example.com",
                phone: "+919876543210",
                company: "Northstar Labs",
                status: "review",
                created_at: "2026-12-01T09:00:00Z",
                updated_at: "2026-12-01T09:05:00Z",
                missing_contact: false,
              },
            ],
            total: 1,
            limit: 20,
            offset: 0,
          })
        );
      }
      if (url.includes("/leads?")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 1, limit: 1, offset: 0 })
        );
      }
      if (url.includes("/drafts?")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 2, limit: 1, offset: 0 })
        );
      }
      if (url.includes("/documents?")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 6, limit: 1, offset: 0 })
        );
      }
      if (url.includes("/events?")) {
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                id: "22222222-2222-2222-2222-222222222222",
                lead_id: null,
                channel: "web",
                external_id: "W-CONF-1",
                occurred_at: "2026-12-01T09:00:00Z",
                message: "Conflicting contact identifiers",
                subject: null,
                identity_conflict: true,
                created_at: "2026-12-01T09:00:00Z",
              },
            ],
            total: 1,
            limit: 10,
            offset: 0,
          })
        );
      }
      return Promise.resolve(jsonResponse({}));
    });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText("Ananya Rao")).toBeInTheDocument();
    expect(screen.getByText("Northstar Labs")).toBeInTheDocument();
    expect(
      screen.getByText(/1 unresolved identity conflict event/i)
    ).toBeInTheDocument();
    expect(screen.getByText("API connected")).toBeInTheDocument();
  });

  it("displays failed run error_code on Lead Detail and handles Process error", async () => {
    const leadId = "11111111-1111-1111-1111-111111111111";
    const eventId = "33333333-3333-3333-3333-333333333333";

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/drafts?")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 1, offset: 0 })
        );
      }
      if (url.endsWith(`/leads/${leadId}`)) {
        return Promise.resolve(
          jsonResponse({
            id: leadId,
            name: "Riya Sen",
            email: "riya@example.com",
            phone: null,
            company: "Sen Studio",
            status: "new",
            created_at: "2026-12-01T09:00:00Z",
            updated_at: "2026-12-01T09:00:00Z",
            missing_contact: false,
            events: [
              {
                id: eventId,
                lead_id: leadId,
                channel: "web",
                external_id: "W-101",
                occurred_at: "2026-12-01T09:00:00Z",
                message: "Need CRM automation.",
                subject: null,
                identity_conflict: false,
                created_at: "2026-12-01T09:00:00Z",
              },
            ],
            latest_drafts: [],
            latest_qualification: null,
            latest_extraction: null,
            latest_run: {
              id: "44444444-4444-4444-4444-444444444444",
              event_id: eventId,
              state: "failed",
              extraction: null,
              model: "gemini-3.8-flash",
              prompt_version: "extract-v1+draft-v1",
              error_code: "PROVIDER_RATE_LIMITED",
              latency_ms: null,
              created_at: "2026-12-01T09:01:00Z",
              finished_at: "2026-12-01T09:01:02Z",
            },
          })
        );
      }
      if (url.endsWith(`/events/${eventId}/process`) && init?.method === "POST") {
        return Promise.resolve(
          jsonResponse(
            {
              detail: {
                code: "PROVIDER_RATE_LIMITED",
                message: "AI provider rate limit exceeded.",
              },
            },
            503
          )
        );
      }
      return Promise.resolve(jsonResponse({}));
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={[`/leads/${leadId}`]}>
        <Routes>
          <Route path="/*" element={<App />} />
        </Routes>
      </MemoryRouter>
    );

    expect(await screen.findByText("Riya Sen")).toBeInTheDocument();
    expect(screen.getByText("PROVIDER_RATE_LIMITED")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /process \/ retry/i }));
    expect(
      await screen.findByText("AI provider rate limit exceeded.")
    ).toBeInTheDocument();
  });

  it("handles stale revision 409 recovery in Review Queue", async () => {
    const draftId = "55555555-5555-5555-5555-555555555555";
    let currentRevision = 1;

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/drafts?")) {
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                id: draftId,
                run_id: "66666666-6666-6666-6666-666666666666",
                event_id: "77777777-7777-7777-7777-777777777777",
                lead_id: "11111111-1111-1111-1111-111111111111",
                body: "CRM discovery covers lead intake.",
                citation_chunk_ids: [],
                citations: [
                  {
                    chunk_id: "88888888-8888-8888-8888-888888888888",
                    document_id: "99999999-9999-9999-9999-999999999999",
                    title: "CRM Policy",
                    source: "synthetic://KB01",
                    version: 1,
                    page_number: null,
                    excerpt: "CRM discovery covers lead intake.",
                    similarity: null,
                  },
                ],
                status: "pending",
                revision: currentRevision,
                created_at: "2026-12-01T09:00:00Z",
                lead_name: "Ananya Rao",
                lead_email: "ananya@example.com",
                lead_phone: null,
                lead_status: "review",
                extraction: {
                  category: "tech",
                  requirements: ["CRM automation"],
                  budget_inr: null,
                  urgency: null,
                  evidence_quotes: ["Need CRM"],
                  qualification: "ready",
                },
                reviews: [],
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          })
        );
      }
      if (url.endsWith(`/drafts/${draftId}`)) {
        return Promise.resolve(
          jsonResponse({
            id: draftId,
            run_id: "66666666-6666-6666-6666-666666666666",
            event_id: "77777777-7777-7777-7777-777777777777",
            lead_id: "11111111-1111-1111-1111-111111111111",
            body: "CRM discovery covers lead intake.",
            citation_chunk_ids: ["88888888-8888-8888-8888-888888888888"],
            citations: [
              {
                chunk_id: "88888888-8888-8888-8888-888888888888",
                document_id: "99999999-9999-9999-9999-999999999999",
                title: "CRM Policy",
                source: "synthetic://KB01",
                version: 1,
                page_number: null,
                excerpt: "CRM discovery covers lead intake.",
                similarity: null,
              },
            ],
            status: "pending",
            revision: currentRevision,
            created_at: "2026-12-01T09:00:00Z",
            lead_name: "Ananya Rao",
            lead_email: "ananya@example.com",
            lead_phone: null,
            lead_status: "review",
            extraction: {
              category: "tech",
              requirements: ["CRM automation"],
              budget_inr: null,
              urgency: null,
              evidence_quotes: ["Need CRM"],
              qualification: "ready",
            },
            reviews: [],
          })
        );
      }
      if (url.endsWith(`/drafts/${draftId}/review`) && init?.method === "POST") {
        currentRevision = 2;
        return Promise.resolve(
          jsonResponse(
            {
              detail: {
                code: "STALE_DRAFT_REVISION",
                message: "Draft revision is stale; reload before reviewing.",
              },
            },
            409
          )
        );
      }
      return Promise.resolve(jsonResponse({}));
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/review"]}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText("CRM Policy (v1)")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^approve$/i }));

    expect(await screen.findByText("STALE_DRAFT_REVISION")).toBeInTheDocument();
    const reloadBtn = screen.getByRole("button", { name: /reload latest/i });
    await user.click(reloadBtn);

    await waitFor(() => {
      expect(screen.queryByText("STALE_DRAFT_REVISION")).not.toBeInTheDocument();
    });
  });

  it("renders Knowledge Base abstention and RBAC 403 error banner", async () => {
    window.localStorage.setItem("leadops.actor_role", "reviewer");
    const docId = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/drafts?")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 1, offset: 0 })
        );
      }
      if (url.includes("/documents?")) {
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                id: docId,
                fixture_key: "KB08",
                title: "Pending Pricing",
                source: "synthetic://KB08",
                version: 1,
                content_hash: "abcdef1234567890",
                state: "pending",
                created_by: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                created_at: "2026-12-01T09:00:00Z",
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          })
        );
      }
      if (url.endsWith(`/documents/${docId}/activate`) && init?.method === "POST") {
        return Promise.resolve(
          jsonResponse(
            {
              detail: {
                code: "INSUFFICIENT_ROLE",
                message: "Admin role is required to manage knowledge documents.",
              },
            },
            403
          )
        );
      }
      if (url.endsWith("/knowledge/ask") && init?.method === "POST") {
        return Promise.resolve(
          jsonResponse({
            answer: "I do not have approved information on this.",
            abstained: true,
            citations: [],
          })
        );
      }
      return Promise.resolve(jsonResponse({}));
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/knowledge"]}>
        <App />
      </MemoryRouter>
    );

    expect(await screen.findByText("Pending Pricing")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^activate$/i }));
    expect(await screen.findByText("INSUFFICIENT_ROLE")).toBeInTheDocument();

    await user.type(
      screen.getByLabelText(/ask about approved services/i),
      "What is the exact price?"
    );
    await user.click(screen.getByRole("button", { name: /ask assistant/i }));
    expect(
      await screen.findByText("I do not have approved information on this.")
    ).toBeInTheDocument();
  });
});
