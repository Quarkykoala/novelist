import type { Case, EvidenceRef, ExtractedFact } from "@/lib/case/types"

export const extractFacts = (c: Case): readonly ExtractedFact[] => {
  const facts: ExtractedFact[] = []

  // Simple extraction from events
  for (const ev of c.events) {
    if (ev.body && ev.body.toLowerCase().includes("pricing")) {
      facts.push({
        key: "pricing_discussed",
        value: true,
        evidenceRefs: [{ sourceType: "event", sourceId: ev.id }],
      })
    }
    if (ev.body && /seats|quantity|\d+/.test(ev.body)) {
      const match = ev.body.match(/(\d+)/)
      if (match && match[1]) {
        facts.push({
          key: "quantity_mentioned",
          value: parseInt(match[1], 10),
          evidenceRefs: [{ sourceType: "event", sourceId: ev.id }],
        })
      }
    }
  }

  // From artifacts
  for (const art of c.artifacts) {
    const promised = art.extractedFields["promised_date"]
    if (promised) {
      facts.push({
        key: "promised_date",
        value: promised,
        evidenceRefs: art.evidenceRefs,
      })
    }
  }

  return facts
}