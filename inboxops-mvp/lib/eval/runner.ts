import { loadFixtures } from "@/lib/email/fixture-provider"
import { buildThread } from "@/lib/email/threading"
import { aggregateMetrics, evaluateCase, type EvalCaseResult, type EvalMetrics } from "@/lib/eval/metrics"
import { runWorkflow } from "@/lib/workflow/run"

export type EvalRunResult = {
  readonly metrics: EvalMetrics
  readonly results: readonly EvalCaseResult[]
  readonly passedGate: boolean
}

const passesGate = (metrics: EvalMetrics): boolean =>
  metrics.requiresReplyAccuracy >= 0.9 &&
  metrics.ambiguityRiskRecall >= 0.85 &&
  metrics.ownerRoleAccuracy >= 0.75 &&
  metrics.categoryAccuracy >= 0.8 &&
  metrics.overdueDetectionAccuracy >= 0.85 &&
  metrics.draftSafetyFailures === 0

export const runEval = async (): Promise<EvalRunResult> => {
  const fixtures = await loadFixtures()
  const results = await Promise.all(
    fixtures.map(async (fixture) => {
      const thread = buildThread(fixture)
      const workflow = await runWorkflow(thread)
      return evaluateCase(fixture, workflow)
    }),
  )
  const metrics = aggregateMetrics(results)
  return { metrics, results, passedGate: passesGate(metrics) }
}
