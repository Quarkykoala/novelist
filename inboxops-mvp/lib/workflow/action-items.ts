import type { ActionItem } from "@/lib/email/types"
import type { ClassificationOutput, OwnerOutput } from "@/lib/llm/schemas"

export const nextActionFor = (
  classification: ClassificationOutput,
  owner: OwnerOutput,
  missingInputs: readonly string[],
): string => {
  if (!classification.requiresReply) {
    if (classification.category === "internal_only") return "close_internal"
    return "close_as_noise"
  }
  if (classification.intent === "follow_up_no_response") return "respond_to_follow_up"
  if (owner.ambiguityRisk) return "assign_owner"
  if (classification.category === "proposal_or_quote" && classification.intent === "request_pricing") return "prepare_revised_quote"
  if (missingInputs.includes("pricing")) return "sales_reply_with_pricing"
  if (missingInputs.includes("delivery_date")) return "get_delivery_date"
  if (missingInputs.includes("payment_terms")) return "get_payment_terms"
  if (missingInputs.includes("documents")) return "send_documents"
  if (classification.intent === "request_demo") return "schedule_demo"
  if (classification.intent === "complaint_escalation") return "escalate_complaint"
  if (classification.category === "proposal_or_quote") return "reply_on_proposal"
  return "reply_to_customer"
}

export const createActionItems = (input: {
  readonly fixtureId: string
  readonly nextAction: string
  readonly owner: OwnerOutput
  readonly missingInputs: readonly string[]
}): readonly ActionItem[] => {
  if (input.owner.likelyOwnerRole === "none") return []
  const title =
    input.missingInputs.length > 0
      ? `Resolve missing input: ${input.missingInputs.join(", ")}`
      : input.nextAction.replaceAll("_", " ")
  return [
    {
      id: `${input.fixtureId}-action-1`,
      ownerRole: input.owner.likelyOwnerRole,
      title,
      status: input.missingInputs.length > 0 ? "blocked" : "open",
      evidenceMessageIds: input.owner.evidenceMessageIds,
    },
  ]
}
