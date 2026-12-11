import type { Case, ExtractedFact, Obligation, Exception, AutomationOutput } from "@/lib/case/types"

export const generateAutomations = (
  c: Case,
  facts: readonly ExtractedFact[],
  obligations: readonly Obligation[],
  exceptions: readonly Exception[],
): readonly AutomationOutput[] => {
  const autos: AutomationOutput[] = []

  if (exceptions.length > 0) {
    autos.push({
      id: `${c.id}-auto-block`,
      caseId: c.id,
      kind: "internal_nudge",
      body: `Internal nudge: resolve exceptions before customer communication. Evidence: ${exceptions.flatMap((e) => e.evidenceRefs.map((r) => r.sourceId)).join(", ")}`,
      evidenceRefs: exceptions.flatMap((e) => e.evidenceRefs),
      riskWarnings: ["Case blocked on exceptions"],
      missingInputs: obligations.filter((o) => o.type === "missing_information").map((o) => o.title),
      status: "blocked",
    })
  } else if (obligations.length > 0) {
    autos.push({
      id: `${c.id}-auto-nudge`,
      caseId: c.id,
      kind: "internal_nudge",
      body: `Please resolve: ${obligations.map((o) => o.title).join("; ")}`,
      evidenceRefs: obligations.flatMap((o) => o.evidenceRefs),
      riskWarnings: [],
      missingInputs: [],
      status: "needs_input",
    })
  } else {
    autos.push({
      id: `${c.id}-auto-summary`,
      caseId: c.id,
      kind: "status_summary",
      body: "Case appears ready. All obligations satisfied based on current evidence.",
      evidenceRefs: facts.flatMap((f) => f.evidenceRefs),
      riskWarnings: [],
      missingInputs: [],
      status: "ready",
    })
  }

  return autos
}