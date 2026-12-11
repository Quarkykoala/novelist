import type {
  ClassificationOutput,
  DraftOutput,
  EmailMessageInput,
  FixtureThread,
  OwnerOutput,
  OwnerRole,
  SlaStatus,
  WorkflowStatus,
} from "@/lib/llm/schemas"

export type User = {
  readonly name: string
  readonly email: string
  readonly role: OwnerRole
}

export type NormalizedMessage = EmailMessageInput & {
  readonly cleanedText: string
  readonly direction: "inbound_external" | "outbound_internal" | "outbound_external" | "internal"
}

export type EmailThread = {
  readonly fixture: FixtureThread
  readonly threadId: string
  readonly subjectNormalized: string
  readonly messages: readonly NormalizedMessage[]
  readonly externalParticipants: readonly string[]
  readonly internalParticipants: readonly string[]
  readonly lastMessageAt: Date
  readonly lastCustomerMessageAt: Date | null
  readonly lastInternalReplyAt: Date | null
}

export type SlaOutput = {
  readonly slaStatus: SlaStatus
  readonly slaDeadline: string | null
  readonly isOverdue: boolean
  readonly evidenceMessageIds: readonly string[]
}

export type ActionItem = {
  readonly id: string
  readonly ownerRole: OwnerRole
  readonly title: string
  readonly status: "open" | "blocked" | "closed"
  readonly evidenceMessageIds: readonly string[]
}

export type DecisionLog = {
  readonly id: string
  readonly at: string
  readonly step: string
  readonly summary: string
  readonly confidence: number
  readonly evidenceMessageIds: readonly string[]
}

export type WorkflowRun = {
  readonly fixtureId: string
  readonly threadId: string
  readonly status: WorkflowStatus
  readonly classification: ClassificationOutput
  readonly owner: OwnerOutput
  readonly sla: SlaOutput
  readonly actionItems: readonly ActionItem[]
  readonly draft: DraftOutput
  readonly decisionLog: readonly DecisionLog[]
  readonly summary: string
  readonly nextAction: string
}
