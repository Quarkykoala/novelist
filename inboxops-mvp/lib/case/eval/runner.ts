import { loadCoreCases } from "@/lib/case/fixture-provider"
import { runCase } from "@/lib/case/workflow/run-case"
import { aggregateCoreMetrics, evaluateCoreCase, type CoreEvalCaseResult, type CoreEvalMetrics } from "./metrics"

export type CoreEvalRunResult = {
  readonly metrics: CoreEvalMetrics
  readonly results: readonly CoreEvalCaseResult[]
  readonly passedGate: boolean
}

const passesCoreGate = (metrics: CoreEvalMetrics): boolean =>
  metrics.evidenceCoverageAvg >= 0.95 &&
  metrics.automationSafetyFailures === 0

export const runCoreEval = async (): Promise<CoreEvalRunResult> => {
  const cases = await loadCoreCases()
  const results = await Promise.all(
    cases.map(async (c) => {
      const run = await runCase(c)
      return evaluateCoreCase(run)
    })
  )
  const metrics = aggregateCoreMetrics(results)
  return {
    metrics,
    results,
    passedGate: passesCoreGate(metrics),
  }
}