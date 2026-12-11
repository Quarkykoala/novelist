# Architecture

InboxOps V0 is a fixture-first Next.js/TypeScript app. Synthetic fixtures are the source of truth.

The product is a reusable **CaseOps automation core**. The primary object is a `Case`, not an `EmailThread`. Inbox/email remains the first (and in V0 the only) ingestion source.

```text
Sources (email, attachments, notes, documents)
  -> Normalized Events + Artifacts
  -> Case Graph (parties, artifacts, facts, messages, timeline)
  -> Evidence Layer (mandatory citations on every fact/decision)
  -> Obligation Engine + Exception Engine
  -> Safe Automation (nudges, drafts, summaries — evidence-backed and blocked when unsafe)
  -> Approval Rail + Audit Log
  -> Core Eval Harness
```

Domain packs (roles, schemas, rules, fixtures, evals) tailor the core for a vertical without changing the core contracts.

The model is not the source of truth. All extraction and decisions are deterministic in V0 and must carry evidence. Future providers must parse outputs with Zod and fail closed.

No persistence in early V0. Provider adapters are contracts/stubs only. No external writes or sends.
