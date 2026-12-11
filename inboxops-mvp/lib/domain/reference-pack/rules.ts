import type { Case } from "@/lib/case/types"

export function referenceObligationRules(c: Case) {
  // Example extension: if customs related artifacts, add specific obligation
  const hasCustomsDoc = c.artifacts.some(a => a.type.includes("customs"))
  return hasCustomsDoc ? ["file_customs_entry"] : []
}

export function referenceMilestones(c: Case) {
  return ["intake", "evidence_complete", "obligations_cleared", "approved"]
}