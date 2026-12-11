import type { CaseRun } from "@/lib/case/types"

export function CaseDetail({ run }: { run: CaseRun }) {
  return <div>Case: {run.case.title} — see full page for details</div>
}