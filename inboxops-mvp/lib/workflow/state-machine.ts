import type { SlaOutput } from "@/lib/email/types"
import type { ClassificationOutput, DraftOutput, OwnerOutput, WorkflowStatus } from "@/lib/llm/schemas"

export const determineStatus = (
  classification: ClassificationOutput,
  owner: OwnerOutput,
  sla: SlaOutput,
  draft: DraftOutput,
): WorkflowStatus => {
  if (!classification.requiresReply) {
    return classification.category === "internal_only" ? "closed" : "noise"
  }
  if (sla.isOverdue) return "overdue"
  if (owner.ambiguityRisk || owner.confidence < 0.75) return "ambiguous_owner"
  if (draft.missingInputs.length > 0) return "waiting_internal_input"
  if (draft.status === "draft_ready") return "draft_ready"
  return "owner_suggested"
}
