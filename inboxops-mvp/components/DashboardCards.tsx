import type { DemoThread } from "@/lib/workflow/demo-data"

type Card = {
  readonly label: string
  readonly value: number
  readonly tone: "ok" | "warn" | "risk"
}

export function DashboardCards({ threads }: Readonly<{ readonly threads: readonly DemoThread[] }>) {
  const cards: readonly Card[] = [
    { label: "Open threads", value: threads.filter((item) => item.run.classification.requiresReply).length, tone: "warn" },
    { label: "Overdue customer replies", value: threads.filter((item) => item.run.sla.isOverdue).length, tone: "risk" },
    { label: "Ambiguous owners", value: threads.filter((item) => item.run.owner.ambiguityRisk).length, tone: "risk" },
    { label: "Waiting internal input", value: threads.filter((item) => item.run.status === "waiting_internal_input").length, tone: "warn" },
    { label: "Drafts ready", value: threads.filter((item) => item.run.draft.status === "draft_ready" && item.run.draft.draftType === "customer_reply").length, tone: "ok" },
    { label: "Noise/internal closed", value: threads.filter((item) => item.run.status === "noise" || item.run.status === "closed").length, tone: "ok" },
  ]
  return (
    <section className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))" }}>
      {cards.map((card) => (
        <div className="panel" key={card.label}>
          <div className="muted">{card.label}</div>
          <strong className={card.tone} style={{ fontSize: 28 }}>{card.value}</strong>
        </div>
      ))}
    </section>
  )
}
