import type { WorkflowRun } from "@/lib/email/types"

export function ClassificationPanel({ run }: Readonly<{ readonly run: WorkflowRun }>) {
  return (
    <section className="panel">
      <h2>Classification</h2>
      <p><strong>{run.classification.category}</strong> / {run.classification.intent}</p>
      <p>Urgency: {run.classification.urgency}</p>
      <p>Requires reply: {run.classification.requiresReply ? "yes" : "no"}</p>
      <p>Confidence: {run.classification.confidence}</p>
      <p>Evidence: {run.classification.evidenceMessageIds.join(", ")}</p>
    </section>
  )
}
