import type { AuditEntry, EvidenceRef } from "@/lib/case/types"

export function createAuditEntry(params: {
  caseId: string
  actor: string
  action: string
  evidenceRefs?: readonly EvidenceRef[]
}): AuditEntry {
  return {
    id: `${params.caseId}-audit-${Date.now()}`,
    caseId: params.caseId,
    at: new Date().toISOString(),
    actor: params.actor,
    action: params.action,
    evidenceRefs: params.evidenceRefs ? [...params.evidenceRefs] : [],
  }
}

export function appendAudit(current: readonly AuditEntry[], entry: AuditEntry): readonly AuditEntry[] {
  return [...current, entry]
}