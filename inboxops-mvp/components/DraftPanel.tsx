import type { WorkflowRun } from "@/lib/email/types"

export function DraftPanel({ run }: Readonly<{ readonly run: WorkflowRun }>) {
  return (
    <section className="panel">
      <h2>App-internal draft</h2>
      <p className="warn"><strong>Fixture data only • No external sending • Approval required</strong></p>
      <p>Status: <span className="badge">{run.draft.status}</span> Type: {run.draft.draftType}</p>
      <p>Human approval is required even for mock send.</p>
      <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{run.draft.body}</pre>
      {run.draft.missingInputs.length > 0 ? <p className="risk">Missing: {run.draft.missingInputs.join(", ")}</p> : null}
      {run.draft.riskWarnings.map((warning) => <p className="warn" key={warning}>{warning}</p>)}
    </section>
  )
}
