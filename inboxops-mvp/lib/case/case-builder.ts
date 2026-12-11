import type { Case, CaseEvent, Artifact, Party } from "./schemas"
import { CaseSchema } from "./schemas"

export function buildCase(input: {
  id: string
  title: string
  parties: readonly Party[]
  events?: readonly CaseEvent[]
  artifacts?: readonly Artifact[]
}): Case {
  const now = new Date().toISOString()

  const caseObj: Case = {
    id: input.id,
    title: input.title,
    status: "open",
    parties: [...input.parties],
    events: input.events ? [...input.events] : [],
    artifacts: input.artifacts ? [...input.artifacts] : [],
    extractedFacts: [],
    timeline: [],
    createdAt: now,
    updatedAt: now,
  }

  return CaseSchema.parse(caseObj)
}

export function addEvent(current: Case, event: CaseEvent): Case {
  const updated: Case = {
    ...current,
    events: [...current.events, event],
    updatedAt: new Date().toISOString(),
  }
  return CaseSchema.parse(updated)
}

export function addArtifact(current: Case, artifact: Artifact): Case {
  const updated: Case = {
    ...current,
    artifacts: [...current.artifacts, artifact],
    updatedAt: new Date().toISOString(),
  }
  return CaseSchema.parse(updated)
}