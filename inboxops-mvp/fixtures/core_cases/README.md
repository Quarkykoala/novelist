# Core Case Fixtures (Domain-Neutral)

These fixtures prove the reusable CaseOps core (ingestion, case graph, evidence, obligations, exceptions, safe automation, approval) independently of any vertical.

## Rules
- Every fact, obligation, exception, and automation output must carry `evidenceRefs`.
- No invented commitments or dates without evidence.
- Cases are synthetic. No real customer data.

## Usage
Loaded by `lib/case/fixture-provider.ts` and exercised by the core eval harness.

See `docs/CORE_OFFERING.md` for the eight modules these fixtures exercise.