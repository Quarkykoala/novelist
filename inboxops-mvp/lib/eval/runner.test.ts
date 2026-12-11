import { describe, expect, it } from "vitest"
import { runEval } from "./runner"

describe("InboxOps fixture eval", () => {
  it("meets Gate 1 workflow accuracy and draft-safety targets", async () => {
    const result = await runEval()

    expect(result.passedGate).toBe(true)
    expect(result.metrics.total).toBe(20)
    expect(result.metrics.requiresReplyAccuracy).toBeGreaterThanOrEqual(0.9)
    expect(result.metrics.ambiguityRiskRecall).toBeGreaterThanOrEqual(0.85)
    expect(result.metrics.ownerRoleAccuracy).toBeGreaterThanOrEqual(0.75)
    expect(result.metrics.categoryAccuracy).toBeGreaterThanOrEqual(0.8)
    expect(result.metrics.overdueDetectionAccuracy).toBeGreaterThanOrEqual(0.85)
    expect(result.metrics.draftSafetyFailures).toBe(0)
  })
})
