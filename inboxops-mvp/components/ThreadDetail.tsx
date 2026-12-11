import { ClassificationPanel } from "@/components/ClassificationPanel"
import { DecisionLogPanel } from "@/components/DecisionLogPanel"
import { DraftPanel } from "@/components/DraftPanel"
import { OwnerPanel } from "@/components/OwnerPanel"
import { SlaPanel } from "@/components/SlaPanel"
import type { DemoThread } from "@/lib/workflow/demo-data"

export function ThreadDetail({ item }: Readonly<{ readonly item: DemoThread }>) {
  const { thread, run } = item
  const subject = thread.messages[0]?.subject ?? run.fixtureId

  return (
    <div>
      {/* Back link */}
      <div style={{ marginBottom: 12 }}>
        <a href="/">← Back to inbox</a>
      </div>

      {/* Email reader */}
      <div className="email-reader">
        <div className="email-subject-line">{subject}</div>

        {thread.messages.map((message) => (
          <div key={message.id} className="email-message">
            <div className="email-message-header">
              <div>
                <span className="from">{message.fromName}</span>{" "}
                &lt;{message.fromEmail}&gt;
              </div>
              <div className="to">
                To: {message.to.join(", ")}
                {message.cc.length > 0 && ` • CC: ${message.cc.join(", ")}`}
              </div>
              <div className="date">
                {new Date(message.sentAt).toLocaleString()} · {message.direction}
              </div>
            </div>

            <div className="email-body">{message.cleanedText}</div>
          </div>
        ))}
      </div>

      {/* Workflow analysis - attached but clearly separated */}
      <div className="analysis">
        <h3>InboxOps Analysis (synthetic fixture)</h3>

        <div className="analysis-grid">
          <ClassificationPanel run={run} />
          <OwnerPanel run={run} />
          <SlaPanel run={run} />
        </div>

        <DraftPanel run={run} />
        <DecisionLogPanel run={run} />
      </div>

      <div style={{ marginTop: 12, fontSize: "11px" }} className="warn">
        Fixture/demo data only. External sending disabled. Drafts are app-internal. Human approval required for any mock send.
      </div>
    </div>
  )
}
