import type { Approval } from "@/lib/case/types"

export type ApprovalAction = "approve" | "reject" | "request_changes"

export function applyApproval(currentApprovals: readonly Approval[], newApproval: Approval): readonly Approval[] {
  // Simple: append, in real would transition state
  return [...currentApprovals, newApproval]
}

export function isCaseApproved(approvals: readonly Approval[]): boolean {
  return approvals.some(a => a.action === "approve")
}