import type { EmailMessageInput } from "@/lib/llm/schemas"
import type { NormalizedMessage } from "@/lib/email/types"

const normalizeBody = (body: string): string => body.replace(/\s+/g, " ").trim()

const domainOf = (email: string): string => {
  const parts = email.toLowerCase().split("@")
  return parts.length === 2 ? parts[1] ?? "" : ""
}

const isInternalEmail = (email: string, internalDomains: readonly string[]): boolean =>
  internalDomains.includes(domainOf(email))

export const normalizeMessages = (
  messages: readonly EmailMessageInput[],
  internalDomains: readonly string[],
): readonly NormalizedMessage[] =>
  messages
    .map((message) => {
      const fromInternal = isInternalEmail(message.fromEmail, internalDomains)
      const recipients = [...message.to, ...message.cc]
      const hasExternalRecipient = recipients.some((recipient) =>
        !isInternalEmail(recipient, internalDomains),
      )
      const direction: NormalizedMessage["direction"] = fromInternal
        ? hasExternalRecipient
          ? "outbound_external"
          : "internal"
        : "inbound_external"
      return { ...message, cleanedText: normalizeBody(message.bodyText), direction }
    })
    .sort((left, right) => Date.parse(left.sentAt) - Date.parse(right.sentAt))
