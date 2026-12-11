import { loadFixtures } from "@/lib/email/fixture-provider"
import { buildThread } from "@/lib/email/threading"
import type { EmailThread, WorkflowRun } from "@/lib/email/types"
import { runWorkflow } from "@/lib/workflow/run"

export type DemoThread = {
  readonly thread: EmailThread
  readonly run: WorkflowRun
}

export const loadDemoThreads = async (): Promise<readonly DemoThread[]> => {
  const fixtures = await loadFixtures()
  return Promise.all(
    fixtures.map(async (fixture) => {
      const thread = buildThread(fixture)
      const run = await runWorkflow(thread)
      return { thread, run }
    }),
  )
}

export const loadDemoThread = async (fixtureId: string): Promise<DemoThread | null> => {
  const threads = await loadDemoThreads()
  return threads.find((thread) => thread.run.fixtureId === fixtureId) ?? null
}
