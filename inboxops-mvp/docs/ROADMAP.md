# Roadmap

## Next phase (Core CaseOps offering first)

1. Define stable core offering documentation (ingestion, case graph, evidence, obligations, exceptions, safe automation, approval/audit, domain packs).
2. Introduce domain-neutral Case schemas and builders (replace Thread as primary object).
3. Add core fixture set and deterministic CaseOps workflow (facts, obligations, exceptions, evidence coverage).
4. Expand eval harness to prove the reusable core independently of any vertical.
5. Build automation command center UI (cases grouped by obligations/exceptions, not inbox table).
6. Add approval and audit rail as core primitives.
7. Add domain pack interface + reference pack.
8. Plan first serious vertical pack (customs/logistics) in a separate plan.

## Still out of scope (this phase)

- Real provider connections or writes (Gmail, Outlook, Nylas, Unipile, portals, etc.).
- External sending, filing, payment, or mutation.
- Any domain pack that bypasses evidence, approval, or core eval requirements.
- Persistence until needed for multi-step approval history or demo.
- Full vertical implementation before core is proven.
