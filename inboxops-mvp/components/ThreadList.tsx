import Link from "next/link"
import type { DemoThread } from "@/lib/workflow/demo-data"

function getInitials(name: string): string {
  return name
    .split(" ")
    .map((n) => n[0])
    .join("")
    .slice(0, 2)
    .toUpperCase()
}

function getSnippet(text: string): string {
  const cleaned = text.replace(/\s+/g, " ").trim()
  return cleaned.length > 85 ? cleaned.slice(0, 82) + "…" : cleaned
}

export function ThreadList({ threads }: Readonly<{ readonly threads: readonly DemoThread[] }>) {
  return (
    <div className="email-list">
      {threads.map(({ thread, run }) => {
        const latestMsg = thread.messages[thread.messages.length - 1]
        const fromName = latestMsg?.fromName || "Unknown"
        const snippet = latestMsg ? getSnippet(latestMsg.cleanedText) : ""
        const subject = thread.messages[0]?.subject ?? run.fixtureId

        return (
          <Link
            key={run.fixtureId}
            href={`/threads/${run.fixtureId}`}
            className="email-row"
          >
            <div className="email-avatar">
              {getInitials(fromName)}
            </div>

            <div className="email-content">
              <div className="email-from">{fromName}</div>
              <div className="email-subject">{subject}</div>
              <div className="email-snippet">{snippet}</div>
            </div>

            <div className="email-meta">
              <div className="email-badges">
                <span className={`badge ${run.classification.urgency === "critical" || run.classification.urgency === "high" ? "high" : ""}`}>
                  {run.classification.urgency}
                </span>
                <span className="badge status">{run.owner.likelyOwnerRole}</span>
                {run.owner.ambiguityRisk && (
                  <span className="badge ambiguous">ambiguous</span>
                )}
                {run.sla.isOverdue && (
                  <span className="badge overdue">overdue</span>
                )}
                {run.draft.draftType !== "none" && (
                  <span className="badge draft-ready">{run.draft.draftType}</span>
                )}
              </div>
              <div>{new Date(thread.lastMessageAt).toLocaleDateString()}</div>
            </div>
          </Link>
        )
      })}
    </div>
  )
}
