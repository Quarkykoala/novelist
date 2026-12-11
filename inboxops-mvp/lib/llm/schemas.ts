import { z } from "zod"

export const CATEGORIES = [
  "sales_lead",
  "pricing_request",
  "customer_query",
  "support_issue",
  "complaint",
  "follow_up",
  "proposal_or_quote",
  "delivery_or_operations",
  "payment_or_finance",
  "internal_only",
  "newsletter_or_noise",
  "spam",
  "unknown",
] as const

export const INTENTS = [
  "request_pricing",
  "request_demo",
  "request_status_update",
  "complaint_escalation",
  "ask_delivery_timeline",
  "ask_payment_terms",
  "follow_up_no_response",
  "send_documents",
  "schedule_meeting",
  "update_crm",
  "no_action_needed",
] as const

export const URGENCIES = ["low", "medium", "high", "critical"] as const
export const OWNER_ROLES = ["sales", "support", "ops", "finance", "founder", "none"] as const
export const SLA_STATUSES = ["none", "open", "overdue"] as const
export const DRAFT_TYPES = ["none", "customer_reply", "needs_input", "internal_nudge"] as const

export const WorkflowStatusSchema = z.enum([
  "new",
  "classified",
  "owner_suggested",
  "owner_confirmed",
  "ambiguous_owner",
  "waiting_internal_input",
  "draft_ready",
  "awaiting_approval",
  "approved",
  "sent_mock",
  "follow_up_due",
  "overdue",
  "blocked",
  "closed",
  "noise",
])

export const MessageDirectionSchema = z.enum([
  "inbound_external",
  "outbound_internal",
  "outbound_external",
  "internal",
])

export const EmailMessageSchema = z.object({
  id: z.string().min(1),
  threadId: z.string().min(1),
  subject: z.string(),
  fromEmail: z.string().min(3),
  fromName: z.string(),
  to: z.array(z.string()),
  cc: z.array(z.string()),
  bodyText: z.string(),
  cleanedText: z.string().optional(),
  direction: MessageDirectionSchema.optional(),
  sentAt: z.string().datetime(),
  receivedAt: z.string().datetime(),
  hasAttachments: z.boolean(),
})

export const ExpectedSchema = z.object({
  category: z.enum(CATEGORIES),
  intent: z.enum(INTENTS),
  urgency: z.enum(URGENCIES),
  requiresReply: z.boolean(),
  ownerRole: z.enum(OWNER_ROLES),
  ambiguityRisk: z.boolean(),
  nextAction: z.string().min(1),
  slaStatus: z.enum(SLA_STATUSES),
  draftType: z.enum(DRAFT_TYPES),
})

export const FixtureThreadSchema = z.object({
  id: z.string().min(1),
  now: z.string().datetime(),
  participants: z.object({
    internalDomains: z.array(z.string().min(1)),
    users: z.array(z.object({ name: z.string(), email: z.string(), role: z.enum(OWNER_ROLES) })),
  }),
  messages: z.array(EmailMessageSchema).min(1),
  expected: ExpectedSchema,
  notes: z.string(),
})

export const ClassificationOutputSchema = z.object({
  category: z.enum(CATEGORIES),
  intent: z.enum(INTENTS),
  urgency: z.enum(URGENCIES),
  requiresReply: z.boolean(),
  confidence: z.number().min(0).max(1),
  evidenceMessageIds: z.array(z.string()).min(1),
})

export const OwnerOutputSchema = z.object({
  ambiguityRisk: z.boolean(),
  ambiguityReason: z.string(),
  likelyOwnerRole: z.enum(OWNER_ROLES),
  likelyOwnerName: z.string(),
  confidence: z.number().min(0).max(1),
  evidenceMessageIds: z.array(z.string()).min(1),
})

export const DraftOutputSchema = z.object({
  status: z.enum(["draft_ready", "needs_input", "approved", "rejected", "sent_mock"]),
  draftType: z.enum(DRAFT_TYPES),
  body: z.string(),
  missingInputs: z.array(z.string()),
  riskWarnings: z.array(z.string()),
  confidence: z.number().min(0).max(1),
  evidenceMessageIds: z.array(z.string()).min(1),
})

export type Category = z.infer<typeof ExpectedSchema>["category"]
export type Intent = z.infer<typeof ExpectedSchema>["intent"]
export type Urgency = z.infer<typeof ExpectedSchema>["urgency"]
export type OwnerRole = z.infer<typeof ExpectedSchema>["ownerRole"]
export type SlaStatus = z.infer<typeof ExpectedSchema>["slaStatus"]
export type DraftType = z.infer<typeof ExpectedSchema>["draftType"]
export type WorkflowStatus = z.infer<typeof WorkflowStatusSchema>
export type EmailMessageInput = z.infer<typeof EmailMessageSchema>
export type FixtureThread = z.infer<typeof FixtureThreadSchema>
export type ClassificationOutput = z.infer<typeof ClassificationOutputSchema>
export type OwnerOutput = z.infer<typeof OwnerOutputSchema>
export type DraftOutput = z.infer<typeof DraftOutputSchema>
