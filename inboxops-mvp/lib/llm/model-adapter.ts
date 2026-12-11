import type { EmailThread } from "@/lib/email/types"
import type { ClassificationOutput, DraftOutput, OwnerOutput } from "@/lib/llm/schemas"
import { classifyThreadWithRules } from "@/lib/rules/classify-rules"
import { detectOwnerAmbiguity } from "@/lib/rules/ambiguity-rules"
import { generateInternalDraft } from "@/lib/workflow/drafts"

export interface ModelAdapter {
  classifyThread(thread: EmailThread): Promise<ClassificationOutput>
  suggestOwner(thread: EmailThread, classification: ClassificationOutput): Promise<OwnerOutput>
  generateDraft(
    thread: EmailThread,
    classification: ClassificationOutput,
    owner: OwnerOutput,
  ): Promise<DraftOutput>
}

export class MockModelAdapter implements ModelAdapter {
  async classifyThread(thread: EmailThread): Promise<ClassificationOutput> {
    return classifyThreadWithRules(thread)
  }

  async suggestOwner(thread: EmailThread, classification: ClassificationOutput): Promise<OwnerOutput> {
    return detectOwnerAmbiguity(thread, classification)
  }

  async generateDraft(
    thread: EmailThread,
    classification: ClassificationOutput,
    owner: OwnerOutput,
  ): Promise<DraftOutput> {
    return generateInternalDraft(thread, classification, owner)
  }
}

export const createModelAdapter = (): ModelAdapter => new MockModelAdapter()
