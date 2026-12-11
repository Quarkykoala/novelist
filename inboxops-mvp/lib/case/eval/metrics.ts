import type { CaseRun } from "@/lib/case/types"

export type CoreEvalCaseResult = {
  readonly caseId: string
  readonly passed: boolean
  readonly failures: readonly string[]
  readonly evidenceCoverage: number
  readonly obligationCount: number
  readonly exceptionCount: number
}

export type CoreEvalMetrics = {
  readonly total: number
  readonly evidenceCoverageAvg: number
  readonly obligationDetectionRate: number
  readonly exceptionDetectionRate: number
  readonly automationSafetyFailures: number
}

const hasEvidence = (refs: readonly { sourceId: string }[]): boolean => refs.length > 0

export const evaluateCoreCase = (run: CaseRun): CoreEvalCaseResult => {
  const failures: string[] = []

  // Evidence coverage
  const allEvidenceItems = [
    ...run.case.extractedFacts,
    ...run.obligations,
    ...run.exceptions,
    ...run.automations,
  ]
  const withEvidence = allEvidenceItems.filter(item => hasEvidence(item.evidenceRefs as any))
  const evidenceCoverage = allEvidenceItems.length > 0 ? withEvidence.length / allEvidenceItems.length : 1

  if (evidenceCoverage < 1) failures.push("incomplete_evidence_coverage")

  // Basic safety for automations
  const automationSafetyFailures = run.automations.filter(a => 
    a.evidenceRefs.length === 0 || a.riskWarnings.some(w => w.includes("invented"))
  ).length

  if (automationSafetyFailures > 0) failures.push("automation_safety_violation")

  const passed = failures.length === 0

  return {
    caseId: run.caseId,
    passed,
    failures,
    evidenceCoverage,
    obligationCount: run.obligations.length,
    exceptionCount: run.exceptions.length,
  }
}

export const aggregateCoreMetrics = (results: readonly CoreEvalCaseResult[]): CoreEvalMetrics => {
  const total = results.length
  const avgCoverage = total > 0 ? results.reduce((s, r) => s + r.evidenceCoverage, 0) / total : 0
  const obsRate = total > 0 ? results.filter(r => r.obligationCount > 0).length / total : 0
  const excRate = total > 0 ? results.filter(r => r.exceptionCount > 0).length / total : 0
  const safetyFails = results.reduce((s, r) => s + (r.failures.includes("automation_safety_violation") ? 1 : 0), 0)

  return {
    total,
    evidenceCoverageAvg: Number(avgCoverage.toFixed(4)),
    obligationDetectionRate: Number(obsRate.toFixed(4)),
    exceptionDetectionRate: Number(excRate.toFixed(4)),
    automationSafetyFailures: safetyFails,
  }
}