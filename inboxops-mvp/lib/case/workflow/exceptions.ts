import type { Case, ExtractedFact, Exception, Obligation } from "@/lib/case/types"

export const detectExceptions = (
  c: Case,
  facts: readonly ExtractedFact[],
  obligations: readonly Obligation[],
): readonly Exception[] => {
  const exceptions: Exception[] = []

  // Mismatch detection (simple)
  const customerDate = facts.find((f) => f.key.includes("expected_date") || f.key.includes("timeline"))
  const promised = facts.find((f) => f.key === "promised_date")

  if (customerDate && promised && customerDate.value !== promised.value) {
    exceptions.push({
      id: `${c.id}-exc-mismatch`,
      caseId: c.id,
      type: "mismatched_facts",
      severity: "high",
      description: `Customer expected date (${customerDate.value}) does not match internal promise (${promised.value})`,
      evidenceRefs: [...customerDate.evidenceRefs, ...promised.evidenceRefs],
      status: "open",
    })
  }

  if (obligations.some((o) => o.type === "missing_information")) {
    exceptions.push({
      id: `${c.id}-exc-missing`,
      caseId: c.id,
      type: "missing_inputs",
      severity: "medium",
      description: "Missing information required before safe automation",
      evidenceRefs: obligations.flatMap((o) => o.evidenceRefs),
      status: "open",
    })
  }

  return exceptions
}