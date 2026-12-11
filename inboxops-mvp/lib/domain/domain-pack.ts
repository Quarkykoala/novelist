import type { Case } from "@/lib/case/types"

export interface DomainPack {
  readonly name: string
  readonly roles: readonly string[]
  readonly artifactTypes: readonly string[]
  readonly exceptionTypes: readonly string[]
  readonly obligationRules: (c: Case) => any // extend in future
  readonly milestoneRules?: (c: Case) => any
}

export function loadPack(pack: DomainPack) {
  // In real would validate against core
  return pack
}