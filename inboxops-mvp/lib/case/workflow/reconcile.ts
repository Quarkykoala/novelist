import type { Case, ExtractedFact, EvidenceRef } from "@/lib/case/types"

export type ReconciliationResult = {
  readonly mismatches: readonly {
    readonly key: string
    readonly values: readonly unknown[]
    readonly evidenceRefs: readonly EvidenceRef[]
  }[]
}

export const reconcile = (c: Case, facts: readonly ExtractedFact[]): ReconciliationResult => {
  const mismatches: Array<{
    readonly key: string
    readonly values: readonly unknown[]
    readonly evidenceRefs: EvidenceRef[]
  }> = []

  const byKey: Record<string, { value: unknown; refs: EvidenceRef[] }[]> = {}

  for (const f of facts) {
    const key = f.key
    if (!byKey[key]) byKey[key] = []
    const bucket = byKey[key]!
    bucket.push({ value: f.value, refs: [...f.evidenceRefs] })
  }

  for (const [key, entries] of Object.entries(byKey)) {
    const uniqueValues = new Set(entries.map((e) => JSON.stringify(e.value)))
    if (uniqueValues.size > 1) {
      mismatches.push({
        key,
        values: entries.map((e) => e.value),
        evidenceRefs: entries.flatMap((e) => e.refs),
      })
    }
  }

  return { mismatches }
}