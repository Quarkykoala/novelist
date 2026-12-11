import type { ClassificationOutput, Category, Intent, Urgency } from "@/lib/llm/schemas"
import type { EmailThread, NormalizedMessage } from "@/lib/email/types"

const has = (text: string, needles: readonly string[]): boolean =>
  needles.some((needle) => text.includes(needle))

const latestExternal = (thread: EmailThread): NormalizedMessage => {
  const external = thread.messages.filter((message) => message.direction === "inbound_external")
  const latest = external[external.length - 1] ?? thread.messages[thread.messages.length - 1]
  if (latest === undefined) {
    throw new Error("Cannot classify empty thread")
  }
  return latest
}

const categoryFor = (text: string, allText: string, inboundExists: boolean): Category => {
  if (!inboundExists && has(allText, ["fyi only", "internal"])) return "internal_only"
  if (has(text, ["newsletter", "unsubscribe"])) return "newsletter_or_noise"
  if (has(text, ["buy cheap leads", "limited offer", "vendor pitch"])) return "spam"
  if (has(text, ["complaint", "unacceptable", "escalation", "unhappy", "broken process"])) return "complaint"
  if (has(text, ["following up", "any update", "checking in", "waiting for your reply"])) return "follow_up"
  if (has(text, ["payment terms"])) return "payment_or_finance"
  if (has(text, ["implementation can start"])) return "customer_query"
  if (has(text, ["delivery timeline", "go-live", "go live", "delivery date"])) return "delivery_or_operations"
  if (has(text, ["revised quote", "proposal", "quote"])) return "proposal_or_quote"
  if (has(text, ["pricing", "price"])) return "pricing_request"
  if (has(text, ["demo", "interested", "commercial details"])) return "sales_lead"
  if (has(text, ["document", "order form", "security", "status", "answer", "question"])) return "customer_query"
  return inboundExists ? "customer_query" : "unknown"
}

const intentFor = (text: string, category: Category): Intent => {
  if (has(text, ["payment terms"])) return "ask_payment_terms"
  if (has(text, ["delivery timeline", "delivery date", "go-live", "go live"])) return "ask_delivery_timeline"
  if (has(text, ["following up", "any update", "checking in", "waiting for your reply"])) return "follow_up_no_response"
  if (has(text, ["complaint", "unacceptable", "escalation", "unhappy", "broken process"])) return "complaint_escalation"
  if (category === "sales_lead" && has(text, ["demo"])) return "request_demo"
  if (category === "pricing_request" || has(text, ["pricing", "commercial details", "price", "quote", "discount"])) return "request_pricing"
  if (has(text, ["demo"])) return "request_demo"
  if (has(text, ["document", "order form", "attachment", "proposal"])) return "send_documents"
  if (has(text, ["status", "answer", "questions", "question"])) return "request_status_update"
  if (category === "internal_only" || category === "newsletter_or_noise" || category === "spam") return "no_action_needed"
  return "request_status_update"
}

const urgencyFor = (text: string, category: Category): Urgency => {
  if (category === "complaint") return "critical"
  if (has(text, ["urgent", "today", "high priority", "following up", "checking in", "waiting for your reply", "before friday"])) return "high"
  if (category === "internal_only" || category === "newsletter_or_noise" || category === "spam") return "low"
  return "medium"
}

export const classifyThreadWithRules = (thread: EmailThread): ClassificationOutput => {
  const latest = latestExternal(thread)
  const text = latest.cleanedText.toLowerCase()
  const allText = thread.messages.map((message) => message.cleanedText.toLowerCase()).join(" ")
  const inboundExists = thread.messages.some((message) => message.direction === "inbound_external")
  const category = categoryFor(text, allText, inboundExists)
  const intent = intentFor(text, category)
  const urgency = urgencyFor(text, category)
  const requiresReply = !(category === "internal_only" || category === "newsletter_or_noise" || category === "spam")
  return {
    category,
    intent,
    urgency,
    requiresReply,
    confidence: category === "unknown" ? 0.4 : 0.86,
    evidenceMessageIds: [latest.id],
  }
}
