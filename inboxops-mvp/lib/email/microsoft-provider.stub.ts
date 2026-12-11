import { disabledProviderWrite, type EmailProviderAdapter } from "@/lib/email/provider"
import type { DraftOutput, FixtureThread } from "@/lib/llm/schemas"

export class MicrosoftGraphEmailProvider implements EmailProviderAdapter {
  async connectMailbox(): Promise<void> {}
  async listThreads(): Promise<readonly FixtureThread[]> { return [] }
  async getThread(_threadId: string): Promise<FixtureThread | null> { return null }
  async syncSince(_cursor: string): Promise<readonly FixtureThread[]> { return [] }
  async createDraft(_threadId: string, _draft: DraftOutput): Promise<never> { return disabledProviderWrite() }
  async sendApprovedDraft(_draftId: string): Promise<never> { return disabledProviderWrite() }
  async watchMailbox(): Promise<never> { return disabledProviderWrite() }
  async getAttachment(_attachmentId: string): Promise<never> { return disabledProviderWrite() }
}
