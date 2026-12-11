import { describe, expect, it } from "vitest"
import { applyApproval, isCaseApproved } from "./approval-state"
import type { Approval } from "@/lib/case/types"

describe("approval-state", () => {
  it("tracks approvals with evidence", () => {
    const initial: Approval[] = []
    const approval: Approval = {
      id: "ap1",
      caseId: "c1",
      approver: "asha",
      action: "approve",
      targetId: "draft-1",
      evidenceVisible: [{ sourceType: "event", sourceId: "e1" }],
      at: "2026-01-01T00:00:00Z",
    }
    const after = applyApproval(initial, approval)
    expect(after.length).toBe(1)
    expect(isCaseApproved(after)).toBe(true)
  })
})