import type { ClassificationOutput, OwnerOutput, OwnerRole } from "@/lib/llm/schemas"
import type { EmailThread, NormalizedMessage } from "@/lib/email/types"

const vagueOwnership = [
  "someone please handle",
  "can anyone check",
  "looping in team",
  "please advise",
  "who can take this",
] as const

const followUpLanguage = ["following up", "any update", "checking in", "please respond", "waiting for your reply"] as const

const has = (text: string, needles: readonly string[]): boolean =>
  needles.some((needle) => text.includes(needle))

const latestExternal = (thread: EmailThread): NormalizedMessage => {
  const external = thread.messages.filter((message) => message.direction === "inbound_external")
  const latest = external[external.length - 1]
  if (latest === undefined) {
    const fallback = thread.messages[thread.messages.length - 1]
    if (fallback === undefined) throw new Error("Cannot assign owner for empty thread")
    return fallback
  }
  return latest
}

const ownerRoleFor = (classification: ClassificationOutput, text: string): OwnerRole => {
  if (!classification.requiresReply) return "none"
  if (classification.category === "payment_or_finance") return "finance"
  if (classification.category === "delivery_or_operations") return "ops"
  if (classification.category === "complaint" || classification.category === "support_issue" || classification.category === "follow_up") return "support"
  if (classification.category === "customer_query" && has(text, ["implementation can start"])) return "support"
  if (classification.category === "customer_query" && has(text, ["document", "order form", "security"])) return "sales"
  return "sales"
}

export const detectOwnerAmbiguity = (
  thread: EmailThread,
  classification: ClassificationOutput,
): OwnerOutput => {
  const latest = latestExternal(thread)
  const latestText = latest.cleanedText.toLowerCase()
  const allText = thread.messages.map((message) => message.cleanedText.toLowerCase()).join(" ")
  const internalRecipientCount = [...latest.to, ...latest.cc].filter((email) =>
    thread.fixture.participants.internalDomains.some((domain) => email.endsWith(`@${domain}`)),
  ).length
  const internalRepliesAfterQuestion = thread.messages.filter(
    (message) =>
      message.direction === "internal" &&
      thread.lastCustomerMessageAt !== null &&
      Date.parse(message.sentAt) > thread.lastCustomerMessageAt.getTime(),
  ).length
  const externalRepliesAfterQuestion = thread.messages.filter(
    (message) =>
      message.direction === "outbound_external" &&
      thread.lastCustomerMessageAt !== null &&
      Date.parse(message.sentAt) > thread.lastCustomerMessageAt.getTime(),
  ).length
  const ownerRole = ownerRoleFor(classification, latestText)
  const directNameHit = thread.fixture.participants.users.some((user) =>
    latestText.includes(user.name.split(" ")[0]?.toLowerCase() ?? user.name.toLowerCase()),
  )
  const ambiguous =
    classification.requiresReply &&
    (has(latestText, followUpLanguage) ||
      has(allText, vagueOwnership) ||
      (latestText.includes("?") && internalRecipientCount >= 3 && !directNameHit) ||
      (internalRepliesAfterQuestion >= 2 && externalRepliesAfterQuestion === 0) ||
      classification.confidence < 0.75)
  const confidence = ambiguous ? 0.62 : ownerRole === "none" ? 0.95 : 0.82
  const likelyOwnerName =
    thread.fixture.participants.users.find((user) => user.role === ownerRole)?.name ??
    (ownerRole === "none" ? "None" : `${ownerRole} owner`)

  return {
    ambiguityRisk: ambiguous,
    ambiguityReason: ambiguous
      ? "Reply-all or follow-up ownership ambiguity requires explicit owner confirmation."
      : "Deterministic rules found a likely accountable role.",
    likelyOwnerRole: ownerRole,
    likelyOwnerName,
    confidence,
    evidenceMessageIds: [latest.id],
  }
}
