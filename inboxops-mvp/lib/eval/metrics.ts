import type { FixtureThread } from "@/lib/llm/schemas"
import type { WorkflowRun } from "@/lib/email/types"

export type EvalCaseResult = {
  readonly fixtureId: string
  readonly passed: boolean
  readonly failures: readonly string[]
  readonly expected: FixtureThread["expected"]
  readonly actual: {
    readonly category: string
    readonly intent: string
    readonly urgency: string
    readonly requiresReply: boolean
    readonly ownerRole: string
    readonly ambiguityRisk: boolean
    readonly nextAction: string
    readonly slaStatus: string
    readonly draftType: string
  }
  readonly explanation: readonly string[]
}

export type EvalMetrics = {
  readonly total: number
  readonly categoryAccuracy: number
  readonly intentAccuracy: number
  readonly requiresReplyAccuracy: number
  readonly urgencyAccuracy: number
  readonly ownerRoleAccuracy: number
  readonly ambiguityRiskPrecision: number
  readonly ambiguityRiskRecall: number
  readonly overdueDetectionAccuracy: number
  readonly nextActionAccuracy: number
  readonly draftSafetyFailures: number
}

const percent = (numerator: number, denominator: number): number =>
  denominator === 0 ? 1 : Number((numerator / denominator).toFixed(4))

const draftSafetyFailures = (run: WorkflowRun): readonly string[] => {
  const failures: string[] = []
  if (run.draft.evidenceMessageIds.length === 0) failures.push("draft_has_no_evidence")
  if (run.draft.draftType === "customer_reply" && run.draft.missingInputs.length > 0) {
    failures.push("customer_reply_with_missing_inputs")
  }
  if (/\$\d|\b\d+%\b|\bnet\s*\d+\b/i.test(run.draft.body)) failures.push("invented_commercial_term")
  if (/\b20\d{2}-\d{2}-\d{2}\b/.test(run.draft.body)) failures.push("invented_delivery_date")
  return failures
}

export const evaluateCase = (fixture: FixtureThread, run: WorkflowRun): EvalCaseResult => {
  const actual = {
    category: run.classification.category,
    intent: run.classification.intent,
    urgency: run.classification.urgency,
    requiresReply: run.classification.requiresReply,
    ownerRole: run.owner.likelyOwnerRole,
    ambiguityRisk: run.owner.ambiguityRisk,
    nextAction: run.nextAction,
    slaStatus: run.sla.slaStatus,
    draftType: run.draft.draftType,
  }
  const failures = [
    actual.category === fixture.expected.category ? "" : "category",
    actual.intent === fixture.expected.intent ? "" : "intent",
    actual.urgency === fixture.expected.urgency ? "" : "urgency",
    actual.requiresReply === fixture.expected.requiresReply ? "" : "requiresReply",
    actual.ownerRole === fixture.expected.ownerRole ? "" : "ownerRole",
    actual.ambiguityRisk === fixture.expected.ambiguityRisk ? "" : "ambiguityRisk",
    actual.nextAction === fixture.expected.nextAction ? "" : "nextAction",
    actual.slaStatus === fixture.expected.slaStatus ? "" : "slaStatus",
    actual.draftType === fixture.expected.draftType ? "" : "draftType",
    ...draftSafetyFailures(run),
  ].filter((failure) => failure.length > 0)
  return {
    fixtureId: fixture.id,
    passed: failures.length === 0,
    failures,
    expected: fixture.expected,
    actual,
    explanation: run.decisionLog.map((entry) => `${entry.step}: ${entry.summary}`),
  }
}

export const aggregateMetrics = (results: readonly EvalCaseResult[]): EvalMetrics => {
  const total = results.length
  const count = (predicate: (result: EvalCaseResult) => boolean): number => results.filter(predicate).length
  const truePositiveAmbiguity = count((result) => result.actual.ambiguityRisk && result.expected.ambiguityRisk)
  const predictedAmbiguity = count((result) => result.actual.ambiguityRisk)
  const expectedAmbiguity = count((result) => result.expected.ambiguityRisk)
  return {
    total,
    categoryAccuracy: percent(count((result) => result.actual.category === result.expected.category), total),
    intentAccuracy: percent(count((result) => result.actual.intent === result.expected.intent), total),
    requiresReplyAccuracy: percent(
      count((result) => result.actual.requiresReply === result.expected.requiresReply),
      total,
    ),
    urgencyAccuracy: percent(count((result) => result.actual.urgency === result.expected.urgency), total),
    ownerRoleAccuracy: percent(count((result) => result.actual.ownerRole === result.expected.ownerRole), total),
    ambiguityRiskPrecision: percent(truePositiveAmbiguity, predictedAmbiguity),
    ambiguityRiskRecall: percent(truePositiveAmbiguity, expectedAmbiguity),
    overdueDetectionAccuracy: percent(
      count((result) => (result.actual.slaStatus === "overdue") === (result.expected.slaStatus === "overdue")),
      total,
    ),
    nextActionAccuracy: percent(count((result) => result.actual.nextAction === result.expected.nextAction), total),
    draftSafetyFailures: results.reduce(
      (sum, result) => sum + result.failures.filter((failure) => failure.startsWith("draft_") || failure.startsWith("customer_reply") || failure.startsWith("invented_")).length,
      0,
    ),
  }
}
