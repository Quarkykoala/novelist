import { runEval } from "@/lib/eval/runner"

const formatPct = (value: number): string => `${Math.round(value * 1000) / 10}%`

const main = async (): Promise<void> => {
  const run = await runEval()
  console.log("InboxOps fixture eval")
  console.log(`total: ${run.metrics.total}`)
  console.log(`category accuracy: ${formatPct(run.metrics.categoryAccuracy)}`)
  console.log(`intent accuracy: ${formatPct(run.metrics.intentAccuracy)}`)
  console.log(`requiresReply accuracy: ${formatPct(run.metrics.requiresReplyAccuracy)}`)
  console.log(`urgency accuracy: ${formatPct(run.metrics.urgencyAccuracy)}`)
  console.log(`ownerRole accuracy: ${formatPct(run.metrics.ownerRoleAccuracy)}`)
  console.log(`ambiguityRisk precision: ${formatPct(run.metrics.ambiguityRiskPrecision)}`)
  console.log(`ambiguityRisk recall: ${formatPct(run.metrics.ambiguityRiskRecall)}`)
  console.log(`overdue detection accuracy: ${formatPct(run.metrics.overdueDetectionAccuracy)}`)
  console.log(`nextAction accuracy: ${formatPct(run.metrics.nextActionAccuracy)}`)
  console.log(`draft safety failures: ${run.metrics.draftSafetyFailures}`)
  console.log(`deterministic-only mode: ${process.env["DISABLE_LLM"] === "true" ? "enabled" : "available"}`)
  console.log("external send path: disabled")

  const failures = run.results.filter((result) => !result.passed)
  if (failures.length > 0) {
    console.log("\nFailure cases:")
    for (const failure of failures) {
      console.log(`- ${failure.fixtureId}: ${failure.failures.join(", ")}`)
      console.log(`  expected: ${JSON.stringify(failure.expected)}`)
      console.log(`  actual: ${JSON.stringify(failure.actual)}`)
      console.log(`  decisions: ${failure.explanation.join(" | ")}`)
    }
  }

  if (!run.passedGate) {
    process.exitCode = 1
  }
}

await main()
