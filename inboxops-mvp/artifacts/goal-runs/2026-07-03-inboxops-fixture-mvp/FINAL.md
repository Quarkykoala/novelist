# InboxOps Fixture-First MVP - Final Run

## Decision

ACCEPT.

Gate 1 workflow/eval acceptance targets are met on 20 synthetic fixtures. Gate 2 minimal UI ships with fixture-only, mock-send visible safety text. Gate 3 docs and verification are complete. No external send path exists and no real provider is connected.

## What was built

- Strict TypeScript Next.js App Router skeleton with fixture-only data flow.
- 20 synthetic evaluated email thread fixtures under `fixtures/email_threads/threads.json`.
- Deterministic email normalizer, thread builder, classifier, owner/reply-all ambiguity detector, SLA engine, action item creator, app-internal draft generator, and evidence-backed decision log.
- Mock model adapter behind Zod-parsed contracts, with `DISABLE_LLM=true` deterministic-only mode.
- Provider adapter contracts and stubs for Gmail, Microsoft Graph, Nylas, and Unipile; all draft/send methods throw `ExternalProviderWriteDisabledError`.
- Eval runner (`npm run eval`) with aggregate metrics and failure cases.
- Minimal operational dashboard, thread detail, classification/owner/SLA/action/draft/decision-log panels; "Fixture/demo data only," "External sending disabled," and "Mock send only" visible near approval context.
- Gate 3 docs: `docs/ARCHITECTURE.md`, `docs/STATE_MACHINE.md`, `docs/EVALS.md`, `docs/SECURITY_AND_APPROVALS.md`, `docs/PROVIDER_INTEGRATION_OPTIONS.md`, `docs/ROADMAP.md`, plus `DESIGN.md` and `README.md`.

## How to run

```powershell
npm install
npm run eval
npm run typecheck
npm run lint
npm test
npm run build
npm start
```

Set `DISABLE_LLM=true` to force deterministic-only mode.

## Verification evidence (commands actually run)

- `npm install --verbose` -> exit 0 (Windows Node v24.11.1, npm 11.6.2).
- `npm run eval` -> 20/20 fixtures; category 100, intent 100, requiresReply 100, urgency 100, ownerRole 100, ambiguityRisk precision 100, ambiguityRisk recall 100, overdue 100, nextAction 100, draft safety failures 0. `deterministic-only mode: available` and `external send path: disabled` printed.
- `DISABLE_LLM=true; npm run eval` -> identical metrics; header reports `deterministic-only mode: enabled`.
- `npm run typecheck` -> `tsc --noEmit` exit 0.
- `npm run lint` -> `eslint .` exit 0 with typed rules including `@typescript-eslint/no-unnecessary-condition`.
- `npm test` -> `vitest run` 1 test file / 1 test passed (`lib/eval/runner.test.ts`).
- `npm run build` -> `next build` produced static dashboard and 20 SSG `threads/[id]` routes with no errors.
- `npm start` -> Next.js production server on `http://localhost:3000/`; `Invoke-WebRequest /` returned 200; Playwright smoke captured dashboard and `/threads/fx-006-reply-all-five` (screenshots saved by the browser MCP under `.playwright-mcp/`). Server was stopped after smoke.

## Gate 1 acceptance vs targets

| Metric | Target | Actual |
|---|---|---|
| requiresReply accuracy | >= 90% | 100% |
| ambiguityRisk recall | >= 85% | 100% |
| ownerRole accuracy | >= 75% | 100% |
| category accuracy | >= 80% | 100% |
| overdue detection accuracy | >= 85% | 100% |
| draft hallucination failures | 0 | 0 |
| external send path | none | none (stubs throw) |
| DISABLE_LLM=true deterministic mode | works | works |

## Screens implemented

- `/` dashboard with cards and thread table.
- `/threads/[id]` detail with thread summary, messages, classification, owner/ambiguity, SLA/action, app-internal draft, and evidence-backed decision log.

## Important files added

- `package.json`, `tsconfig.json`, `next.config.mjs`, `eslint.config.mjs`, `vitest.config.ts`, `next-env.d.ts`.
- `app/layout.tsx`, `app/page.tsx`, `app/threads/[id]/page.tsx`, `app/globals.css`.
- `components/DashboardCards.tsx`, `components/ThreadList.tsx`, `components/ThreadDetail.tsx`, plus `Classification`, `Owner`, `Sla`, `Draft`, and `DecisionLog` panels.
- `lib/llm/schemas.ts`, `lib/llm/model-adapter.ts`.
- `lib/email/types.ts`, `lib/email/normalize.ts`, `lib/email/threading.ts`, `lib/email/fixture-provider.ts`, `lib/email/provider.ts`, plus Gmail/Microsoft/Nylas/Unipile stub adapters.
- `lib/rules/classify-rules.ts`, `lib/rules/ambiguity-rules.ts`, `lib/rules/sla-rules.ts`.
- `lib/workflow/action-items.ts`, `lib/workflow/drafts.ts`, `lib/workflow/decisions.ts`, `lib/workflow/state-machine.ts`, `lib/workflow/run.ts`, `lib/workflow/demo-data.ts`.
- `lib/eval/metrics.ts`, `lib/eval/runner.ts`, `lib/eval/runner.test.ts`, `scripts/run-eval.ts`.
- `fixtures/email_threads/threads.json` (20 scenarios).
- `README.md`, `DESIGN.md`, `docs/PRODUCT_THESIS.md`, `docs/REFERENCE_NOTES.md`, `docs/ARCHITECTURE.md`, `docs/STATE_MACHINE.md`, `docs/EVALS.md`, `docs/SECURITY_AND_APPROVALS.md`, `docs/PROVIDER_INTEGRATION_OPTIONS.md`, `docs/ROADMAP.md`.

## Known gaps

- Only 20 fixtures. Expansion to 50 is deferred until the workflow shape stabilizes.
- No persistence layer; approvals/mock-send state transitions are not stored yet.
- Mock model adapter only; no real OpenAI-compatible provider path is wired.
- Provider adapters are stubs; all write paths throw by design.
- Full visual QA dual-oracle loop was not run; UI verification is a light Playwright smoke on dashboard and one thread detail page.

## Risks / blockers

- Pioneer background subagents kept failing during setup with `direct_model_requires_credits`; final verification was performed with direct tools instead. This did not affect implementation.
- `npm install` on this Windows host took roughly two minutes on first run; retries with a longer timeout succeed.
- 2 moderate npm audit findings were reported by npm at install time; `npm audit fix --force` was not run because it may introduce breaking changes and was not requested.

## Recommended next phase

1. Expand fixtures to 50 with harder ambiguity, escalation, and multi-round follow-ups.
2. Add app-internal approval/edit/reject/mock-send state transitions with minimal persistence.
3. Introduce an OpenAI-compatible structured-output adapter behind Zod parse-or-fail-closed.
4. Run security review before any provider auth or mailbox scope.
5. Only then prototype a read-only provider sync path.
