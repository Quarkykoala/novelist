import type { Exception } from "@/lib/case/types"
export function ExceptionList({ items }: { items: readonly Exception[] }) {
  return <ul>{items.map(i => <li key={i.id}>{i.description}</li>)}</ul>
}