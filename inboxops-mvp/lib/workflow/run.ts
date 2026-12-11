import type { EmailThread, WorkflowRun } from "@/lib/email/types"
import { createModelAdapter } from "@/lib/llm/model-adapter"
import { evaluateSla } from "@/lib/rules/sla-rules"
import { createActionItems, nextActionFor } from "@/lib/workflow/action-items"
import { decision } from "@/lib/workflow/decisions"
import { determineStatus } from "@/lib/workflow/state-machine"

export const runWorkflow = async (thread: EmailThread): Promise<WorkflowRun> => {
  const adapter = createModelAdapter()
  const classification = await adapter.classifyThread(thread)
  const owner = await adapter.suggestOwner(thread, classification)
  const sla = evaluateSla(thread, classification)
  const draft = await adapter.generateDraft(thread, classification, owner)
  const nextAction = nextActionFor(classification, owner, draft.missingInputs)
  const actionItems = createActionItems({ fixtureId: thread.fixture.id, nextAction, owner, missingInputs: draft.missingInputs })
  const status = determineStatus(classification, owner, sla, draft)
  const at = thread.fixture.now
  const decisionLog = [
    decision({ id: `${thread.fixture.id}-d1`, at, step: "classification", summary: `${classification.category}/${classification.intent}`, confidence: classification.confidence, evidenceMessageIds: classification.evidenceMessageIds }),
    decision({ id: `${thread.fixture.id}-d2`, at, step: "owner", summary: `${owner.likelyOwnerRole}: ${owner.ambiguityReason}`, confidence: owner.confidence, evidenceMessageIds: owner.evidenceMessageIds }),
    decision({ id: `${thread.fixture.id}-d3`, at, step: "sla", summary: sla.slaStatus, confidence: 0.9, evidenceMessageIds: sla.evidenceMessageIds }),
    decision({ id: `${thread.fixture.id}-d4`, at, step: "draft", summary: draft.draftType, confidence: draft.confidence, evidenceMessageIds: draft.evidenceMessageIds }),
  ]
  return {
    fixtureId: thread.fixture.id,
    threadId: thread.threadId,
    status,
    classification,
    owner,
    sla,
    actionItems,
    draft,
    decisionLog,
    summary: `${classification.category} thread requiring ${nextAction}`,
    nextAction,
  }
}
