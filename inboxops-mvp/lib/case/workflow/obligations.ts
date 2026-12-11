import type { Case, ExtractedFact, Obligation } from "@/lib/case/types"

export const detectObligations = (c: Case, facts: readonly ExtractedFact[]): readonly Obligation[] => {
  const obligations: Obligation[] = []

  const hasPricing = facts.some((f) => f.key === "pricing_discussed")
  if (hasPricing && !c.parties.find((p) => p.role === "finance")) {
    obligations.push({
      id: `${c.id}-obl-pricing`,
      caseId: c.id,
      type: "missing_information",
      title: "Provide pricing for requested quantity",
      owner: "sales",
      evidenceRefs: [...facts.filter((f) => f.key.includes("pricing") || f.key.includes("quantity")).flatMap((f) => f.evidenceRefs)],
      status: "open",
    })
  }

  const promised = facts.find((f) => f.key === "promised_date")
  if (promised) {
    obligations.push({
      id: `${c.id}-obl-delivery`,
      caseId: c.id,
      type: "deadline_due",
      title: `Confirm delivery against promise ${promised.value}`,
      evidenceRefs: [...(promised.evidenceRefs || [])],
      status: "open",
    })
  }

  return obligations
}