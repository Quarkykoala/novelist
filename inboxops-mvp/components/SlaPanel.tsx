import type { WorkflowRun } from "@/lib/email/types"

export function SlaPanel({ run }: Readonly<{ readonly run: WorkflowRun }>) {
  return (
    <section className="panel">
      <h2>SLA / action</h2>
      <p className={run.sla.isOverdue ? "risk" : "ok"}>SLA: {run.sla.slaStatus}</p>
      <p>Deadline: {run.sla.slaDeadline ?? "none"}</p>
      <p>Next action: <strong>{run.nextAction}</strong></p>
      <ul>
        {run.actionItems.map((item) => (
          <li key={item.id}>{item.ownerRole}: {item.title} ({item.status})</li>
        ))}
      </ul>
    </section>
  )
}
