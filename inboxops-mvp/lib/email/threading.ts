import type { FixtureThread } from "@/lib/llm/schemas"
import type { EmailThread, NormalizedMessage } from "@/lib/email/types"
import { normalizeMessages } from "@/lib/email/normalize"

const unique = (values: readonly string[]): readonly string[] => [...new Set(values)].sort()

const subjectKey = (subject: string): string => subject.replace(/^re:\s*/i, "").trim().toLowerCase()

const lastOf = (messages: readonly NormalizedMessage[]): NormalizedMessage => {
  const message = messages[messages.length - 1]
  if (message === undefined) {
    throw new Error("Thread has no messages")
  }
  return message
}

export const buildThread = (fixture: FixtureThread): EmailThread => {
  const messages = normalizeMessages(fixture.messages, fixture.participants.internalDomains)
  const latest = lastOf(messages)
  const external = messages.filter((message) => message.direction === "inbound_external")
  const internal = messages.filter((message) => message.direction === "internal")
  const outward = messages.filter((message) => message.direction === "outbound_external")
  const externalParticipants = unique(external.map((message) => message.fromEmail))
  const internalParticipants = unique(
    messages.flatMap((message) =>
      [message.fromEmail, ...message.to, ...message.cc].filter((email) =>
        fixture.participants.internalDomains.some((domain) => email.endsWith(`@${domain}`)),
      ),
    ),
  )
  const lastCustomer = external[external.length - 1]
  const lastReply = outward[outward.length - 1] ?? internal[internal.length - 1]

  return {
    fixture,
    threadId: latest.threadId,
    subjectNormalized: subjectKey(latest.subject),
    messages,
    externalParticipants,
    internalParticipants,
    lastMessageAt: new Date(latest.sentAt),
    lastCustomerMessageAt: lastCustomer === undefined ? null : new Date(lastCustomer.sentAt),
    lastInternalReplyAt: lastReply === undefined ? null : new Date(lastReply.sentAt),
  }
}
