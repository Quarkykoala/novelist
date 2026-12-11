import { DashboardCards } from "@/components/DashboardCards"
import { ThreadList } from "@/components/ThreadList"
import { loadDemoThreads } from "@/lib/workflow/demo-data"

export default async function DashboardPage() {
  const threads = await loadDemoThreads()

  return (
    <main className="inbox-shell">
      <div className="inbox-header">
        <h1>InboxOps • Shared Sales &amp; Customer Inbox (fixtures)</h1>
        <span className="safety">Fixture data only • No external send • Human approval required • <a href="/cases">Core Command Center</a></span>
      </div>

      <DashboardCards threads={threads} />

      <section>
        <div style={{ padding: "0 4px 6px", fontSize: "12px", color: "#667085", fontWeight: 500 }}>
          Threads
        </div>
        <ThreadList threads={threads} />
      </section>
    </main>
  )
}
