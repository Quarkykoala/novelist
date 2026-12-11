import type { AutomationOutput } from "@/lib/case/types"
export function AutomationDraft({ item }: { item: AutomationOutput }) {
  return <pre>{item.body}</pre>
}