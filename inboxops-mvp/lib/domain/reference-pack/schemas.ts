import { z } from "zod"

export const ReferenceRoles = ["sales", "ops", "finance", "customer", "importer", "cha", "forwarder"] as const

export const ReferenceArtifactTypes = ["invoice", "packing_list", "bill_of_lading", "email_thread", "customs_doc"] as const

export const ReferenceExceptionTypes = ["mismatched_facts", "missing_inputs", "deadline_risk", "customs_query"] as const

export const ReferencePackSchema = z.object({
  name: z.literal("reference"),
  roles: z.array(z.enum(ReferenceRoles)),
  artifactTypes: z.array(z.enum(ReferenceArtifactTypes)),
})