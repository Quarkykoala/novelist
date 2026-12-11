import { z } from "zod"

// Core identifiers
export const EvidenceRefSchema = z.object({
  sourceType: z.enum(["event", "artifact", "message", "field", "attachment"]),
  sourceId: z.string(),
  field: z.string().optional(),
  timestamp: z.string().datetime().optional(),
})

export const PartySchema = z.object({
  id: z.string(),
  role: z.string(), // e.g. "customer", "sales", "ops", "finance", "importer", "cha"
  name: z.string(),
  email: z.string().optional(),
  entityId: z.string().optional(),
})

// Events and Artifacts (ingestion primitives)
export const CaseEventSchema = z.object({
  id: z.string(),
  type: z.string(), // e.g. "email", "note", "portal_update"
  timestamp: z.string().datetime(),
  from: z.string().optional(),
  to: z.array(z.string()).optional(),
  subject: z.string().optional(),
  body: z.string().optional(),
  evidenceRefs: z.array(EvidenceRefSchema).default([]),
})

export const ArtifactSchema = z.object({
  id: z.string(),
  type: z.string(), // e.g. "invoice", "packing_list", "bill_of_lading"
  name: z.string(),
  extractedFields: z.record(z.string(), z.unknown()).default({}),
  evidenceRefs: z.array(EvidenceRefSchema).default([]),
})

// Core Case
export const CaseSchema = z.object({
  id: z.string(),
  title: z.string(),
  status: z.enum(["open", "blocked", "in_review", "approved", "closed", "exception"]),
  parties: z.array(PartySchema),
  events: z.array(CaseEventSchema),
  artifacts: z.array(ArtifactSchema),
  extractedFacts: z.array(z.object({
    key: z.string(),
    value: z.unknown(),
    evidenceRefs: z.array(EvidenceRefSchema),
  })),
  timeline: z.array(z.object({
    at: z.string().datetime(),
    kind: z.string(),
    summary: z.string(),
    evidenceRefs: z.array(EvidenceRefSchema),
  })),
  createdAt: z.string().datetime(),
  updatedAt: z.string().datetime(),
})

// Obligations
export const ObligationSchema = z.object({
  id: z.string(),
  caseId: z.string(),
  type: z.enum([
    "missing_information",
    "missing_document",
    "owner_assignment",
    "approval_required",
    "reply_required",
    "payment_required",
    "correction_required",
    "deadline_due",
  ]),
  title: z.string(),
  owner: z.string().optional(),
  dueAt: z.string().datetime().optional(),
  evidenceRefs: z.array(EvidenceRefSchema),
  status: z.enum(["open", "blocked", "satisfied"]),
})

// Exceptions
export const ExceptionSchema = z.object({
  id: z.string(),
  caseId: z.string(),
  type: z.enum([
    "mismatched_facts",
    "missing_inputs",
    "unclear_owner",
    "stale_response",
    "conflicting_answers",
    "unsupported_commitment",
    "deadline_risk",
    "blocked_approval",
  ]),
  severity: z.enum(["low", "medium", "high", "critical"]),
  description: z.string(),
  evidenceRefs: z.array(EvidenceRefSchema),
  status: z.enum(["open", "cleared"]),
})

// Safe automation output (draft / nudge / summary)
export const AutomationOutputSchema = z.object({
  id: z.string(),
  caseId: z.string(),
  kind: z.enum(["internal_nudge", "customer_update", "approval_summary", "handoff_summary", "checklist", "status_summary", "next_action"]),
  body: z.string(),
  evidenceRefs: z.array(EvidenceRefSchema),
  riskWarnings: z.array(z.string()).default([]),
  missingInputs: z.array(z.string()).default([]),
  status: z.enum(["ready", "needs_input", "blocked"]),
})

// Approval + Audit
export const ApprovalSchema = z.object({
  id: z.string(),
  caseId: z.string(),
  approver: z.string(),
  action: z.enum(["approve", "reject", "request_changes"]),
  targetId: z.string(), // draft id, obligation id, etc.
  evidenceVisible: z.array(EvidenceRefSchema),
  comment: z.string().optional(),
  at: z.string().datetime(),
})

export const AuditEntrySchema = z.object({
  id: z.string(),
  caseId: z.string(),
  at: z.string().datetime(),
  actor: z.string(),
  action: z.string(),
  before: z.unknown().optional(),
  after: z.unknown().optional(),
  evidenceRefs: z.array(EvidenceRefSchema),
})

// Full run result for a case (core workflow output)
export const CaseRunSchema = z.object({
  caseId: z.string(),
  case: CaseSchema,
  obligations: z.array(ObligationSchema),
  exceptions: z.array(ExceptionSchema),
  automations: z.array(AutomationOutputSchema),
  approvals: z.array(ApprovalSchema),
  auditLog: z.array(AuditEntrySchema),
  summary: z.string(),
})

export type EvidenceRef = z.infer<typeof EvidenceRefSchema>
export type Party = z.infer<typeof PartySchema>
export type CaseEvent = z.infer<typeof CaseEventSchema>
export type Artifact = z.infer<typeof ArtifactSchema>
export type Case = z.infer<typeof CaseSchema>
export type Obligation = z.infer<typeof ObligationSchema>
export type Exception = z.infer<typeof ExceptionSchema>
export type AutomationOutput = z.infer<typeof AutomationOutputSchema>
export type Approval = z.infer<typeof ApprovalSchema>
export type AuditEntry = z.infer<typeof AuditEntrySchema>
export type CaseRun = z.infer<typeof CaseRunSchema>
export type ExtractedFact = {
  readonly key: string
  readonly value: unknown
  readonly evidenceRefs: readonly EvidenceRef[]
}