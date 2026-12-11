import type {
  Artifact,
  AutomationOutput,
  Approval,
  AuditEntry,
  Case,
  CaseEvent,
  CaseRun,
  EvidenceRef,
  Exception,
  Obligation,
  Party,
  ExtractedFact,
} from "./schemas"

export type {
  Artifact,
  AutomationOutput,
  Approval,
  AuditEntry,
  Case,
  CaseEvent,
  CaseRun,
  EvidenceRef,
  Exception,
  Obligation,
  Party,
  ExtractedFact,
}

// Convenience alias used by workflow and UI
export type CoreCase = Case

export type CaseWithRun = {
  readonly case: Case
  readonly run: CaseRun
}