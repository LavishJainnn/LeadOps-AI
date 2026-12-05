import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, draftsApi, leadsApi } from "./client";

describe("API client error normalization", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("parses DomainError envelopes into ApiError with status, code, and message", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          detail: {
            code: "STALE_DRAFT_REVISION",
            message: "Draft revision is stale; reload the latest draft.",
          },
        }),
        { status: 409, headers: { "Content-Type": "application/json" } }
      )
    );

    await expect(
      draftsApi.review("d1", { decision: "approve", revision: 1 })
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 409,
      code: "STALE_DRAFT_REVISION",
      message: "Draft revision is stale; reload the latest draft.",
    });
  });

  it("parses FastAPI 422 validation error arrays into fieldErrors", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          detail: [
            { loc: ["body", "reason"], msg: "reason is required when decision is reject" },
          ],
        }),
        { status: 422, headers: { "Content-Type": "application/json" } }
      )
    );

    try {
      await draftsApi.review("d1", { decision: "reject", revision: 1 });
      expect.fail("Expected ApiError");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(422);
      expect(apiErr.code).toBe("VALIDATION_ERROR");
      expect(apiErr.fieldErrors).toEqual([
        { field: "reason", message: "reason is required when decision is reject" },
      ]);
    }
  });

  it("sends X-User-Role header from localStorage and surfaces network errors cleanly", async () => {
    window.localStorage.setItem("leadops.actor_role", "reviewer");
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));

    await expect(leadsApi.list({})).rejects.toMatchObject({
      status: 0,
      code: "NETWORK_ERROR",
    });

    const headers = fetchSpy.mock.calls[0]?.[1]?.headers as Headers;
    expect(headers.get("X-User-Role")).toBe("reviewer");
  });
});
