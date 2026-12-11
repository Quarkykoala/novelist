import type { Case } from "@/lib/case/types"
import Link from "next/link"

export function CaseQueue({ cases }: { cases: readonly Case[] }) {
  return (
    <div className="email-list">
      {cases.map(c => (
        <Link key={c.id} href={`/cases/${c.id}`} className="email-row">
          <div className="email-content">
            <div className="email-subject">{c.title}</div>
            <div className="email-snippet">Status: {c.status} • Parties: {c.parties.length}</div>
          </div>
        </Link>
      ))}
    </div>
  )
}