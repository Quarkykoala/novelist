import { notFound } from "next/navigation"
import { loadCoreCases } from "@/lib/case/fixture-provider"
import { runCase } from "@/lib/case/workflow/run-case"
import Link from "next/link"

type Props = { params: Promise<{ id: string }> }

export default async function CaseDetailPage({ params }: Props) {
  const { id } = await params
  const cases = await loadCoreCases()
  const base = cases.find(c => c.id === id)
  if (!base) return notFound()

  const run = await runCase(base)

  return (
    <main>
      <Link href="/cases">← Back to command center</Link>

      <div className="email-reader" style={{ marginTop: 12 }}>
        <div className="email-subject-line">{run.case.title} <span className="badge status">{run.case.status}</span></div>

        <div className="email-message">
          <strong>Parties:</strong> {run.case.parties.map(p => `${p.name} (${p.role})`).join(", ")}
        </div>

        <div className="email-message">
          <h3>Extracted Facts (with evidence)</h3>
          <ul>
            {run.case.extractedFacts.map((f, i) => (
              <li key={i}>{f.key}: {JSON.stringify(f.value)} — evidence: {f.evidenceRefs.map(r => r.sourceId).join(", ")}</li>
            ))}
          </ul>
        </div>
      </div>

      <div className="analysis">
        <h3>Obligations</h3>
        {run.obligations.length === 0 ? <p className="ok">None</p> : (
          <ul>
            {run.obligations.map(o => <li key={o.id}>{o.title} — owner: {o.owner || "unassigned"} — evidence: {o.evidenceRefs.length}</li>)}
          </ul>
        )}

        <h3>Exceptions</h3>
        {run.exceptions.length === 0 ? <p className="ok">None</p> : (
          <ul>
            {run.exceptions.map(e => <li key={e.id} className="risk">{e.description} (sev: {e.severity})</li>)}
          </ul>
        )}

        <h3>Safe Automations / Nudges</h3>
        {run.automations.map(a => (
          <div key={a.id} className="panel" style={{ marginBottom: 8 }}>
            <strong>{a.kind}</strong>: {a.body}<br />
            <span className="muted">Evidence: {a.evidenceRefs.map(r => r.sourceId).join(", ")}</span>
            {a.riskWarnings.length > 0 && <div className="warn">Warnings: {a.riskWarnings.join("; ")}</div>}
          </div>
        ))}
      </div>
    </main>
  )
}