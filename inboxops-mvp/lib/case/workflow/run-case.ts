import type { Case, CaseRun } from "@/lib/case/types"
import { extractFacts } from "./extract-facts"
import { detectObligations } from "./obligations"
import { detectExceptions } from "./exceptions"
import { generateAutomations } from "./automation"
import { reconcile } from "./reconcile"
import { createAuditEntry } from "./audit-log"
import { referenceObligationRules } from "@/lib/domain/reference-pack/rules"
// Demonstration of DomainPack usage (Unit 9)
// The core remains pack-agnostic; packs extend via rules.

export const runCase = async (c: Case): Promise<CaseRun> => {
  const facts = extractFacts(c)
  const obligations = detectObligations(c, facts)
  let exceptions = detectExceptions(c, facts, obligations)

  // Core reconciliation
  const recon = reconcile(c, facts)
  for (const m of recon.mismatches) {
    exceptions = [
      ...exceptions,
      {
        id: `${c.id}-exc-recon-${m.key}`,
        caseId: c.id,
        type: "mismatched_facts",
        severity: "high",
        description: `Mismatch on ${m.key}: ${m.values.join(" vs ")}`,
        evidenceRefs: [...m.evidenceRefs],
        status: "open",
      },
    ]
  }

  const automations = generateAutomations(c, facts, obligations, exceptions)
  const auditLog = [
    createAuditEntry({
      caseId: c.id,
      actor: "system",
      action: "core_workflow_run",
      evidenceRefs: facts.flatMap((f) => f.evidenceRefs),
    }),
  ]
  // Demonstrate using a DomainPack on this case (per Unit 9)
  const packExtra = referenceObligationRules(c)


  return {
    caseId: c.id,
    case: c,
    obligations: [...obligations],
    exceptions: [...exceptions],
    automations: [...automations],
    approvals: [],
    auditLog,
    summary: `${c.title} — ${obligations.length} obligations, ${exceptions.length} exceptions (pack demo extras: ${packExtra.length})`,
  }
}