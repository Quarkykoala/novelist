import type { ClassificationOutput, Category } from "@/lib/llm/schemas"
import type { EmailThread, SlaOutput } from "@/lib/email/types"

const HOURS_BY_CATEGORY: Readonly<Record<Category, number | null>> = {
  sales_lead: 4,
  pricing_request: 4,
  customer_query: 8,
  support_issue: 8,
  complaint: 2,
  follow_up: 2,
  proposal_or_quote: 4,
  delivery_or_operations: 8,
  payment_or_finance: 8,
  internal_only: null,
  newsletter_or_noise: null,
  spam: null,
  unknown: 8,
}

export const evaluateSla = (thread: EmailThread, classification: ClassificationOutput): SlaOutput => {
  const latestCustomer = thread.lastCustomerMessageAt
  const latestCustomerMessage = thread.messages.filter((message) => message.direction === "inbound_external").at(-1)
  const hours = HOURS_BY_CATEGORY[classification.category]
  if (!classification.requiresReply || latestCustomer === null || hours === null) {
    return { slaStatus: "none", slaDeadline: null, isOverdue: false, evidenceMessageIds: classification.evidenceMessageIds }
  }
  const hasCustomerFacingAnswer =
    thread.lastInternalReplyAt !== null && thread.lastInternalReplyAt.getTime() > latestCustomer.getTime()
  const deadline = new Date(latestCustomer.getTime() + hours * 60 * 60 * 1000)
  const overdue = new Date(thread.fixture.now).getTime() > deadline.getTime() && !hasCustomerFacingAnswer
  return {
    slaStatus: overdue ? "overdue" : "open",
    slaDeadline: deadline.toISOString(),
    isOverdue: overdue,
    evidenceMessageIds: latestCustomerMessage === undefined ? classification.evidenceMessageIds : [latestCustomerMessage.id],
  }
}
