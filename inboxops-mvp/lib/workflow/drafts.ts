import type { EmailThread } from "@/lib/email/types"
import type { ClassificationOutput, DraftOutput, DraftType, OwnerOutput } from "@/lib/llm/schemas"

const latestEvidence = (thread: EmailThread): string[] => {
  const latest = thread.messages[thread.messages.length - 1]
  if (latest === undefined) throw new Error("Cannot draft for empty thread")
  return [latest.id]
}

export const missingInputsFor = (classification: ClassificationOutput): string[] => {
  if (classification.intent === "request_pricing") return ["pricing"]
  if (classification.intent === "ask_delivery_timeline") return ["delivery_date"]
  if (classification.intent === "ask_payment_terms") return ["payment_terms"]
  if (classification.intent === "send_documents" && classification.category !== "proposal_or_quote") return ["documents"]
  return []
}

const draftTypeFor = (
  classification: ClassificationOutput,
  missingInputs: readonly string[],
  ambiguityRisk: boolean,
): DraftType => {
  if (!classification.requiresReply) return "none"
  if (missingInputs.length > 0) return "needs_input"
  if (ambiguityRisk && classification.intent !== "follow_up_no_response") return "needs_input"
  return "customer_reply"
}

export const generateInternalDraft = (
  thread: EmailThread,
  classification: ClassificationOutput,
  owner: OwnerOutput,
): DraftOutput => {
  const missingInputs = missingInputsFor(classification)
  const draftType = draftTypeFor(classification, missingInputs, owner.ambiguityRisk)
  const evidenceMessageIds = latestEvidence(thread)
  if (draftType === "none") {
    return {
      status: "draft_ready",
      draftType,
      body: "No customer reply needed for this fixture thread.",
      missingInputs: [],
      riskWarnings: [],
      confidence: 0.92,
      evidenceMessageIds,
    }
  }
  if (draftType === "needs_input") {
    return {
      status: "needs_input",
      draftType,
      body: `Internal nudge: ${owner.likelyOwnerName} needs ${missingInputs.length > 0 ? missingInputs.join(", ") : "owner confirmation"} before a customer reply can be approved. Do not invent pricing, dates, terms, documents, or commitments.`,
      missingInputs: owner.ambiguityRisk && missingInputs.length === 0 ? ["owner_assignment"] : [...missingInputs],
      riskWarnings: ["Customer reply blocked until missing internal input is supplied."],
      confidence: 0.9,
      evidenceMessageIds,
    }
  }
  return {
    status: "draft_ready",
    draftType,
    body: "Thanks for the note. We are reviewing this and will follow up with the next clear step shortly.",
    missingInputs: [],
    riskWarnings: ["Human approval required before mock-send."],
    confidence: 0.82,
    evidenceMessageIds,
  }
}
