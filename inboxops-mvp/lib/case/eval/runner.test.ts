import { describe, expect, it } from "vitest"
import { runCoreEval } from "./runner"

describe("Core CaseOps eval", () => {
  it("meets basic core gates on domain-neutral fixtures", async () => {
    const result = await runCoreEval()

    expect(result.passedGate).toBe(true)
    expect(result.metrics.total).toBeGreaterThan(0)
    expect(result.metrics.evidenceCoverageAvg).toBeGreaterThanOrEqual(0.9)
    expect(result.metrics.automationSafetyFailures).toBe(0)
  })
})