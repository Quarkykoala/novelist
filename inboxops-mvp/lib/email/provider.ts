import type { DraftOutput, FixtureThread } from "@/lib/llm/schemas"

export interface EmailProviderAdapter {
  connectMailbox(): Promise<void>
  listThreads(): Promise<readonly FixtureThread[]>
  getThread(threadId: string): Promise<FixtureThread | null>
  syncSince(cursor: string): Promise<readonly FixtureThread[]>
  createDraft(threadId: string, draft: DraftOutput): Promise<never>
  sendApprovedDraft(draftId: string): Promise<never>
  watchMailbox(): Promise<never>
  getAttachment(attachmentId: string): Promise<never>
}

export class ExternalProviderWriteDisabledError extends Error {
  constructor() {
    super("External email provider writes are disabled in V0.")
    this.name = "ExternalProviderWriteDisabledError"
  }
}

export const disabledProviderWrite = (): never => {
  throw new ExternalProviderWriteDisabledError()
}
