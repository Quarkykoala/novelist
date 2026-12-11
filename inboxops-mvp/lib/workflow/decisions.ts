import type { DecisionLog } from "@/lib/email/types"

export const decision = (input: {
  readonly id: string
  readonly at: string
  readonly step: string
  readonly summary: string
  readonly confidence: number
  readonly evidenceMessageIds: readonly string[]
}): DecisionLog => ({
  id: input.id,
  at: input.at,
  step: input.step,
  summary: input.summary,
  confidence: input.confidence,
  evidenceMessageIds: input.evidenceMessageIds,
})
