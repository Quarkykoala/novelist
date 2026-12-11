import { describe, expect, it } from "vitest"
import type { Case, ExtractedFact } from "@/lib/case/types"
import { reconcile } from "./reconcile"

describe("reconcile", () => {
  it("detects mismatched facts with evidence", () => {
    const c: Case = {
      id: "test-case",
      title: "Test",
      status: "open",
      parties: [],
      events: [],
      artifacts: [],
      extractedFacts: [],
      timeline: [],
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    }

    const facts: ExtractedFact[] = [
      { key: "date", value: "2026-07-25", evidenceRefs: [{ sourceType: "event", sourceId: "e1" }] },
      { key: "date", value: "2026-07-30", evidenceRefs: [{ sourceType: "artifact", sourceId: "a1" }] },
    ]

    const result = reconcile(c, facts)
    expect(result.mismatches.length).toBe(1)
    expect(result.mismatches[0]!.key).toBe("date")
    expect(result.mismatches[0]!.values).toContain("2026-07-25")
  })
})