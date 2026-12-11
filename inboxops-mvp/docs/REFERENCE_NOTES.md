# Reference Notes

## Concepts to reuse

- Next.js App Router file routing.
- Zod at every trust boundary (fixtures, extraction, outputs).
- Structured output discipline: all proposals carry confidence + evidence IDs. Never source-of-truth without evidence.
- Case as the primary unit (EmailThread is now an ingestion source/event, not the core object).
- Evidence on every fact, obligation, exception, draft, and decision.
- Core before any vertical: domain packs extend, they do not redefine core contracts.

## What to avoid

- Real Gmail, Outlook, Nylas, Unipile, or any provider write path.
- OAuth scope requests or simulated credentials.
- Provider draft creation or external send paths.
- Treating customs/logistics (or any vertical) as the definition of the core.
- Broad SaaS UI or inbox table as the primary surface (command center around obligations/exceptions first).
- Any feature that bypasses evidence, approval, or core eval requirements.

## Why V0 is fixture-only

Fixture-first development proves the reusable CaseOps core (ingestion → case graph → evidence → obligations/exceptions → safe automation → approval) before sensitive provider access or real customer data exists. It keeps the demo deterministic, safe, repeatable, and reviewable while preserving the differentiator: evidence-backed accountability for operational cases.
