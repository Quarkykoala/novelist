import { loadCoreCases } from "@/lib/case/fixture-provider"
import { runCase } from "@/lib/case/workflow/run-case"
import Link from "next/link"

export default async function CasesCommandCenter() {
  const cases = await loadCoreCases()
  const runs = await Promise.all(cases.map(c => runCase(c)))

  return (
    <main className="inbox-shell">
      <div className="inbox-header">
        <h1>CaseOps Command Center (core fixtures)</h1>
        <span className="safety">Synthetic only • Evidence required • Human approval for actions</span>
      </div>

      <section className="panel">
        <h2>Cases by Obligations &amp; Exceptions</h2>
        <table className="table">
          <thead>
            <tr>
              <th>Case</th>
              <th>Obligations</th>
              <th>Exceptions</th>
              <th>Evidence</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {runs.map(({ case: c, obligations, exceptions }) => {
              const hasEvidence = c.extractedFacts.every(f => f.evidenceRefs.length > 0)
              return (
                <tr key={c.id}>
                  <td><Link href={`/cases/${c.id}`}>{c.title}</Link></td>
                  <td className={obligations.length > 0 ? "warn" : "ok"}>{obligations.length}</td>
                  <td className={exceptions.length > 0 ? "risk" : "ok"}>{exceptions.length}</td>
                  <td className={hasEvidence ? "ok" : "risk"}>{hasEvidence ? "✓" : "missing"}</td>
                  <td><span className="badge status">{c.status}</span></td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>

      <p style={{ fontSize: 12, color: "#667085" }}>
        This is the reusable CaseOps command center surface. Old email inbox remains at / for transition.
      </p>
    </main>
  )
}