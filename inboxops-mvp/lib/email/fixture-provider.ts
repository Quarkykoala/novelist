import { readFile } from "node:fs/promises"
import { join } from "node:path"
import { FixtureThreadSchema, type FixtureThread } from "@/lib/llm/schemas"

const FixturesSchema = FixtureThreadSchema.array()

export const loadFixtures = async (): Promise<readonly FixtureThread[]> => {
  const filePath = join(process.cwd(), "fixtures", "email_threads", "threads.json")
  const raw = await readFile(filePath, "utf8")
  const parsed: unknown = JSON.parse(raw)
  return FixturesSchema.parse(parsed)
}
