import type { WorkflowRun } from "@/lib/email/types"

export function OwnerPanel({ run }: Readonly<{ readonly run: WorkflowRun }>) {
  return (
    <section className="panel">
      <h2>Owner &amp; Ambiguity</h2>
      <p>Likely owner: <strong>{run.owner.likelyOwnerName}</strong> ({run.owner.likelyOwnerRole})</p>
      <p className={run.owner.ambiguityRisk ? "risk" : "ok"}>Ambiguity: {run.owner.ambiguityRisk ? "risk detected" : "clear"}</p>
      <p>{run.owner.ambiguityReason}</p>
      <p>Evidence: {run.owner.evidenceMessageIds.join(", ")}</p>
    </section>
  )
}
