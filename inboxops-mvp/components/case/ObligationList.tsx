import type { Obligation } from "@/lib/case/types"
export function ObligationList({ items }: { items: readonly Obligation[] }) {
  return <ul>{items.map(i => <li key={i.id}>{i.title}</li>)}</ul>
}