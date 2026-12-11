import { readFile } from "node:fs/promises"
import { join } from "node:path"
import { z } from "zod"

import { CaseSchema, type Case } from "@/lib/case/schemas"

export const loadCoreCases = async (): Promise<readonly Case[]> => {
  const filePath = join(process.cwd(), "fixtures", "core_cases", "cases.json")
  const raw = await readFile(filePath, "utf8")
  const parsed: unknown = JSON.parse(raw)
  return z.array(CaseSchema).parse(parsed)
}