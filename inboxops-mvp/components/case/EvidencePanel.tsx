import type { EvidenceRef } from "@/lib/case/types"
export function EvidencePanel({ refs }: { refs: readonly EvidenceRef[] }) {
  return <div>Evidence refs: {refs.length}</div>
}