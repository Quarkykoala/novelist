import type { WorkflowRun } from "@/lib/email/types"

export function DecisionLogPanel({ run }: Readonly<{ readonly run: WorkflowRun }>) {
  return (
    <section className="panel">
      <h2>Evidence-backed decision log</h2>
      <ol>
        {run.decisionLog.map((entry) => (
          <li key={entry.id}>
            <strong>{entry.step}</strong>: {entry.summary} · confidence {entry.confidence} · evidence {entry.evidenceMessageIds.join(", ")}
          </li>
        ))}
      </ol>
    </section>
  )
}
