---
title: "feat: Define Core CaseOps Offering"
type: feat
status: active
date: 2026-07-05
origin: docs/ideation/2026-07-05-inboxops-product-vision-ideation.md
---

# feat: Define Core CaseOps Offering

## Overview

Refocus the product from an inbox assistant into a reusable **CaseOps automation core**.

The core offering is not customs software. The core offering is:

> Turn messy business communication and artifacts into evidence-backed cases, obligations, exceptions, approvals, and safe automations.

Inbox remains the first ingestion wedge because it contains the richest business context: customer asks, internal replies, attachments, approvals, blockers, promises, and operational drift. But inbox is only a source. The product should graduate from `EmailThread` to `Case`.

Customs/logistics should be the first reference vertical pack because it is a strong proving ground for document-heavy, deadline-sensitive, multi-party operations. It should not define the core architecture.

## Problem Frame

Many businesses run their real operations through scattered communication:

- email threads
- attachments
- spreadsheets
- portal screenshots or status updates
- internal approvals
- customer follow-ups
- vendor/partner replies
- manual notes

The painful failures repeat across industries:

- nobody owns the next action
- a customer or partner is waiting
- required information is missing
- two documents or messages disagree
- a deadline, payment, approval, or compliance step is at risk
- someone drafts a response that invents an unsupported promise
- the organization cannot reconstruct who approved what and why

The product should automate the coordination layer around these cases. It should make work harder to drop, easier to audit, and safer to advance.

## Core Offering Definition

### 1. Business Context Ingestion

Collect business signals from inbox-first sources and eventually other sources:

- emails
- attachments
- manual notes
- uploaded documents
- spreadsheets
- portal/status snapshots
- future APIs

Output: normalized `Events` and `Artifacts`.

### 2. Case Graph

Group related events and artifacts into a durable `Case`:

- parties
- entities
- artifacts
- extracted facts
- messages
- obligations
- exceptions
- decisions
- approvals
- timeline

Output: a structured operational case, not a loose thread.

### 3. Evidence Layer

Every extracted fact and system decision must cite where it came from:

- source event
- source artifact
- source field
- source message
- source attachment
- source timestamp

Output: trustable automation, not opaque AI output.

### 4. Obligation Engine

Detect what is owed and by whom:

- missing information
- missing document
- owner assignment
- approval required
- payment required
- reply required
- correction required
- deadline due

Output: accountable work items.

### 5. Exception Engine

Detect when the case cannot safely move forward:

- mismatched facts
- missing inputs
- unclear owner
- stale response
- conflicting internal answers
- unsupported commitment
- deadline risk
- blocked approval

Output: an exception queue operators can clear.

### 6. Safe Automation Layer

Prepare actions while keeping humans in control:

- internal nudges
- customer updates
- approval summaries
- handoff summaries
- document checklists
- status summaries
- next-action recommendations

Output: drafts and recommendations that are evidence-backed and blocked when unsafe.

### 7. Approval And Audit Rail

Record human decisions:

- who approved
- what they approved
- what evidence was visible
- what changed
- what was rejected
- what remains blocked

Output: a reviewable audit trail.

### 8. Domain Pack System

Tailor the same core to different industries using domain packs:

- roles
- artifact types
- field schemas
- exception taxonomy
- obligation rules
- milestone rules
- fixture corpus
- eval expectations

Output: vertical specialization without rewriting the core.

## Requirements Trace

- R1. The plan must prioritize the reusable core offering before any single vertical.
- R2. Inbox remains the first ingestion wedge, but not the product boundary.
- R3. The core unit must evolve from `EmailThread` to `Case`.
- R4. The core must support event/artifact ingestion, case graph construction, evidence, obligations, exceptions, approvals, safe automations, and evals.
- R5. Domain-specific behavior must live in domain packs.
- R6. Customs/logistics may be the first proof pack, but must not dominate the core model.
- R7. V0 must remain fixture-first and synthetic: no real customer data, portal automation, provider writes, or external sends.
- R8. Every extracted fact, obligation, exception, draft, and decision must cite evidence.
- R9. The primary UI should be an automation command center, not an inbox table.
- R10. The eval harness must prove core behavior separately from any vertical pack.

## Scope Boundaries

- No real Gmail, Outlook, Nylas, Unipile, WhatsApp, ICEGATE, DGFT, TMS, ERP, CRM, or portal integration in this phase.
- No external sending.
- No external filing, submission, payment, or mutation.
- No real customer documents in fixtures.
- No generic no-code automation builder.
- No industry-specific compliance advice engine.
- No full CRM, ERP, TMS, claims system, or legal matter management replacement.
- No domain pack that bypasses evidence, approval, or eval requirements.

## Context & Research

### Relevant Code and Patterns

- Existing inbox/thread pipeline:
  - `fixtures/email_threads/threads.json`
  - `lib/email/fixture-provider.ts`
  - `lib/email/threading.ts`
  - `lib/workflow/run.ts`
- Existing trust and workflow primitives:
  - `lib/workflow/decisions.ts`
  - `lib/workflow/action-items.ts`
  - `lib/workflow/drafts.ts`
  - `lib/workflow/state-machine.ts`
  - `lib/eval/metrics.ts`
  - `lib/eval/runner.ts`
- Existing UI proof:
  - `app/page.tsx`
  - `app/threads/[id]/page.tsx`
  - `components/ThreadList.tsx`
  - `components/ThreadDetail.tsx`
- Existing safety docs:
  - `docs/PRODUCT_THESIS.md`
  - `docs/ARCHITECTURE.md`
  - `docs/SECURITY_AND_APPROVALS.md`
  - `docs/EVALS.md`

### Institutional Learnings

- The original InboxOps wedge was not generic drafting. It was accountability under ambiguity: owner ambiguity, SLA risk, internal blockers, evidence-backed decisions, and human-approved drafts.
- The user corrected the direction: the product needs to become a broader automation system. Inbox is the data-rich starting point.
- Customs/logistics matters as a strong first vertical, but the plan should begin with core offerings.
- Preserve fixture-first safety until data handling, approval, provider, and domain review are explicit.
- For shipping/customs/export/logistics consulting work, track time separately and warn near the 35-hour monthly threshold.

### External References

External research is not required for the core plan because this revision is architectural/product-scoping rather than compliance implementation. Future domain packs should use official sources for terminology and constraints when they are planned.

## Key Technical Decisions

- **Core before vertical:** Build a domain-neutral CaseOps core first; add vertical packs only through the domain-pack interface.
- **Case replaces Thread as product object:** `EmailThread` remains an ingestion/source-event primitive, but `Case` owns workflow state.
- **Evidence is mandatory:** No extracted fact, obligation, exception, recommendation, approval, or draft is valid without evidence references.
- **Automation is bounded:** The system prepares, routes, blocks, summarizes, and drafts. It does not externally submit, send, pay, or file in V0.
- **Domain packs are configuration plus rules:** A domain pack can define roles, fields, artifact types, milestones, exceptions, and eval cases, but it cannot bypass core safety contracts.
- **Core evals precede vertical evals:** First prove case creation, evidence coverage, obligation detection, exception detection, safe drafting, and approval constraints on domain-neutral fixtures.
- **Command center is the primary UI:** The user sees cases grouped by obligations and exceptions, not a raw inbox.

## Open Questions

### Resolved During Planning

- **Should the plan center customs/logistics?** No. It should center the reusable core offering.
- **Should customs/logistics still matter?** Yes, as the first reference/proof domain pack after the core primitives exist.
- **Should inbox remain central?** Yes, as the first ingestion source.
- **Should V0 integrate with real systems?** No. V0 remains synthetic and fixture-first.

### Deferred to Implementation

- **Persistence:** Defer until approval state, multi-step case history, or demo needs make in-memory/fixture outputs insufficient.
- **Exact case schema details:** Define the minimal core schema first; refine during implementation against fixtures.
- **Domain pack loading mechanism:** Start with local imports. Defer dynamic loading or plugin-style pack discovery.
- **Component test framework:** The current repo uses Vitest node tests. Add component/browser testing only if implementation needs it.
- **Branding:** The plan uses CaseOps as a working product concept; final naming is not required for implementation.

## High-Level Technical Design

> This illustrates the intended approach and is directional guidance for review, not implementation specification. The implementing agent should treat it as context, not code to reproduce.

```mermaid
flowchart LR
  A["Inbox event"] --> D["Normalized Event"]
  B["Uploaded artifact"] --> E["Normalized Artifact"]
  C["Manual/status note"] --> D
  D --> F["Case Graph"]
  E --> F
  F --> G["Evidence Layer"]
  G --> H["Obligation Engine"]
  G --> I["Exception Engine"]
  H --> J["Automation Queue"]
  I --> J
  J --> K["Safe Drafts / Nudges / Summaries"]
  J --> L["Approval Rail"]
  L --> M["Audit Log"]
  F --> N["Domain Pack Interface"]
  N --> H
  N --> I
  M --> O["Core Eval Harness"]
```

## Implementation Units

- [ ] **Unit 1: Define Core Offering Documentation**

**Goal:** Create a stable product contract for the reusable core before writing new domain code.

**Requirements:** R1, R2, R3, R4, R5, R7

**Dependencies:** None

**Files:**
- Create: `docs/CORE_OFFERING.md`
- Modify: `docs/PRODUCT_THESIS.md`
- Modify: `docs/ARCHITECTURE.md`
- Modify: `docs/ROADMAP.md`
- Modify: `docs/REFERENCE_NOTES.md`

**Approach:**
- Describe the core offering as business case automation from communication and artifacts.
- Define the eight core offering modules: ingestion, case graph, evidence, obligations, exceptions, safe automation, approval/audit, domain packs.
- Position customs/logistics as a later proof pack, not the first layer.
- Preserve fixture-first and no-side-effect safety boundaries.

**Patterns to follow:**
- Existing concise docs style in `docs/PRODUCT_THESIS.md`.
- Existing explicit safety language in `docs/SECURITY_AND_APPROVALS.md`.

**Test scenarios:**
- Documentation clearly distinguishes core offering from vertical packs.
- Documentation explains why inbox is an ingestion wedge, not the product boundary.

**Verification:**
- A reviewer can read `docs/CORE_OFFERING.md` and explain what the platform does without mentioning customs.

- [ ] **Unit 2: Introduce Core Case Schemas**

**Goal:** Add a domain-neutral model for cases, events, artifacts, parties, evidence, obligations, exceptions, automations, approvals, and audit entries.

**Requirements:** R3, R4, R8

**Dependencies:** Unit 1

**Files:**
- Create: `lib/case/types.ts`
- Create: `lib/case/schemas.ts`
- Create: `lib/case/case-builder.ts`
- Test: `lib/case/case-builder.test.ts`
- Modify: `lib/email/types.ts` only if shared evidence or decision types need extraction

**Approach:**
- Keep core primitives industry-neutral.
- Model events as source records, not only email messages.
- Model artifacts as source records, not only attachments.
- Require evidence references for obligations, exceptions, drafts, decisions, and approvals.
- Keep domain-specific fields in generic `facts` or domain payloads until domain packs define stronger schemas.

**Execution note:** Implement schema behavior test-first.

**Patterns to follow:**
- Zod schema style in `lib/llm/schemas.ts`.
- Evidence-bearing decisions in `lib/workflow/decisions.ts`.

**Test scenarios:**
- A minimal case with one event can be parsed and built.
- A case with artifacts and extracted facts can be parsed and built.
- Obligations and exceptions without evidence are rejected.
- Invalid source references fail closed.

**Verification:**
- Core schemas are independent of customs/logistics naming.

- [ ] **Unit 3: Add Core Fixture Set**

**Goal:** Create domain-neutral fixtures that prove the CaseOps core before any vertical pack exists.

**Requirements:** R1, R4, R7, R8, R10

**Dependencies:** Unit 2

**Files:**
- Create: `fixtures/core_cases/cases.json`
- Create: `fixtures/core_cases/README.md`
- Create: `lib/case/fixture-provider.ts`
- Test: `lib/case/fixture-provider.test.ts`

**Approach:**
- Create 10 to 15 synthetic cases across generic business operations:
  - missing document
  - mismatched fields
  - unclear owner
  - overdue reply
  - blocked approval
  - payment pending
  - unsafe customer promise
  - safe-to-close/no-action case
  - customer status update request
  - internal handoff gap
- Use neutral names and generic artifacts so the core is not shaped by customs too early.

**Execution note:** Add fixture parser tests before adding the full fixture set.

**Patterns to follow:**
- `fixtures/email_threads/threads.json`
- `lib/email/fixture-provider.ts`

**Test scenarios:**
- Every fixture parses.
- Every expected obligation/exception cites evidence.
- Fixtures contain no real customer data.

**Verification:**
- Core fixtures can run without importing any domain pack.

- [ ] **Unit 4: Build Core Case Workflow**

**Goal:** Convert case fixtures into deterministic CaseOps outputs.

**Requirements:** R4, R8, R10

**Dependencies:** Units 2 and 3

**Files:**
- Create: `lib/case/workflow/run-case.ts`
- Create: `lib/case/workflow/extract-facts.ts`
- Create: `lib/case/workflow/obligations.ts`
- Create: `lib/case/workflow/exceptions.ts`
- Create: `lib/case/workflow/drafts.ts`
- Create: `lib/case/workflow/decisions.ts`
- Test: `lib/case/workflow/run-case.test.ts`
- Test: `lib/case/workflow/obligations.test.ts`
- Test: `lib/case/workflow/exceptions.test.ts`
- Test: `lib/case/workflow/drafts.test.ts`

**Approach:**
- Build a deterministic core workflow parallel to the existing email workflow.
- Detect generic obligations and exceptions from fixture facts and events.
- Generate safe internal nudges, customer updates, and handoff summaries.
- Block drafts that invent unsupported dates, values, statuses, approvals, payments, or commitments.
- Keep outputs evidence-backed.

**Execution note:** Start with failing tests for evidence requirements and unsafe draft blocking.

**Patterns to follow:**
- `lib/workflow/run.ts`
- `lib/workflow/action-items.ts`
- `lib/workflow/drafts.ts`
- `lib/workflow/state-machine.ts`

**Test scenarios:**
- Missing information creates an obligation.
- Conflicting facts create an exception.
- Unclear owner creates an assignment obligation.
- Unsafe draft is blocked with explicit reason.
- Safe draft cites evidence and stays within known facts.

**Verification:**
- Core workflow can run end-to-end without any vertical pack.

- [ ] **Unit 5: Add Reconciliation Primitive**

**Goal:** Make mismatch detection a core feature, not a customs-specific feature.

**Requirements:** R4, R8, R10

**Dependencies:** Units 2, 3, and 4

**Files:**
- Create: `lib/case/workflow/reconcile.ts`
- Test: `lib/case/workflow/reconcile.test.ts`
- Modify: `lib/case/workflow/run-case.ts`

**Approach:**
- Define generic fact comparison: same field, multiple source values, expected match policy, severity, evidence on both sides.
- Support exact match, missing value, conflicting value, and stale value cases.
- Allow future domain packs to supply field-level comparison rules without changing the core.

**Execution note:** Implement with table-style tests over generic fields.

**Patterns to follow:**
- Current eval comparison style in `lib/eval/metrics.ts`.

**Test scenarios:**
- Matching facts produce no exception.
- Conflicting values produce a mismatch exception with both evidence references.
- Missing required fact produces an obligation, not a mismatch.
- Stale fact can be flagged without overwriting current evidence.

**Verification:**
- Reconciliation works on generic fixture facts and has no customs-specific dependencies.

- [ ] **Unit 6: Expand Eval Harness For Core CaseOps**

**Goal:** Prove the core offering independently of the inbox-only workflow and independently of any domain pack.

**Requirements:** R8, R10

**Dependencies:** Units 3, 4, and 5

**Files:**
- Create: `lib/case/eval/metrics.ts`
- Create: `lib/case/eval/runner.ts`
- Create: `lib/case/eval/runner.test.ts`
- Modify: `scripts/run-eval.ts`
- Modify: `docs/EVALS.md`

**Approach:**
- Keep existing email evals intact.
- Add core CaseOps metrics:
  - case creation success
  - obligation detection accuracy
  - exception detection accuracy
  - mismatch detection precision
  - evidence coverage
  - unsafe draft failures
  - approval gate violations
- Make domain-pack evals an extension point, not the first metric set.

**Execution note:** Preserve existing eval output before appending core CaseOps output.

**Patterns to follow:**
- `lib/eval/runner.ts`
- `lib/eval/metrics.ts`
- `scripts/run-eval.ts`

**Test scenarios:**
- Core eval fails when obligation evidence is missing.
- Core eval fails when exception evidence is missing.
- Core eval fails on invented commitments.
- Existing email eval remains green.

**Verification:**
- `npm run eval` reports both existing email workflow metrics and core CaseOps metrics.

- [ ] **Unit 7: Build Core Automation Command Center UI**

**Goal:** Present the reusable product surface around cases, obligations, exceptions, evidence, and approvals.

**Requirements:** R2, R3, R4, R9

**Dependencies:** Units 4, 5, and 6

**Files:**
- Create: `app/cases/page.tsx`
- Create: `app/cases/[id]/page.tsx`
- Create: `components/case/CaseQueue.tsx`
- Create: `components/case/CaseDetail.tsx`
- Create: `components/case/EvidencePanel.tsx`
- Create: `components/case/ObligationPanel.tsx`
- Create: `components/case/ExceptionPanel.tsx`
- Create: `components/case/AutomationPanel.tsx`
- Create: `components/case/ApprovalRail.tsx`
- Modify: `app/page.tsx`
- Modify: `app/globals.css`

**Approach:**
- Make `/cases` the primary demonstration surface.
- Group cases by operational state: blocked, needs owner, missing input, mismatch, awaiting approval, ready to reply, safe to close.
- Keep `/threads` as source-event detail, not the main product.
- Show evidence and approval status prominently.
- Fix the existing CSS variable typo from `::root` to `:root` while touching visual foundations.

**Patterns to follow:**
- Operational density from `DESIGN.md`.
- Existing components under `components/`, but avoid classifier-output panels as the main experience.

**Test scenarios:**
- A blocked case shows blocker, owner/party, evidence, and next action.
- A mismatch case shows conflicting source values.
- A ready case shows safe automation output and approval state.
- A closed/no-action case does not imply urgent work.
- The UI does not imply real external send or submission.

**Verification:**
- Browser smoke test confirms `/cases` and a case detail page render without console errors and with expected groupings.

- [ ] **Unit 8: Add Approval And Audit Rail**

**Goal:** Make human control and reviewability part of the core offering.

**Requirements:** R4, R7, R8

**Dependencies:** Units 4 and 7

**Files:**
- Create: `lib/case/workflow/approval-state.ts`
- Create: `lib/case/workflow/audit-log.ts`
- Test: `lib/case/workflow/approval-state.test.ts`
- Test: `lib/case/workflow/audit-log.test.ts`
- Modify: `components/case/ApprovalRail.tsx`
- Modify: `docs/SECURITY_AND_APPROVALS.md`
- Modify: `docs/STATE_MACHINE.md`

**Approach:**
- Define fixture-safe states: proposed, needs_input, ready_for_review, approved_internal, rejected, mock_closed.
- Require actor, timestamp, evidence, and reason for approval-like transitions.
- Keep all transitions local/fixture-only unless persistence is later added.
- Make mock/demo state unmistakable.

**Patterns to follow:**
- Existing workflow status documentation in `docs/STATE_MACHINE.md`.
- Draft safety posture in `lib/workflow/drafts.ts`.

**Test scenarios:**
- Cannot approve an automation with unresolved blocking exceptions.
- Cannot approve an evidence-free draft.
- Rejection records reason and actor.
- Mock closure is not confused with external send, submission, or completion.

**Verification:**
- Approval/audit states are reusable by any future domain pack.

- [ ] **Unit 9: Add Domain Pack Interface And Reference Pack**

**Goal:** Add the extension point for vertical tailoring after the core offering exists.

**Requirements:** R5, R6, R10

**Dependencies:** Units 2 through 8

**Files:**
- Create: `lib/domain/domain-pack.ts`
- Create: `lib/domain/reference-pack/schemas.ts`
- Create: `lib/domain/reference-pack/rules.ts`
- Test: `lib/domain/domain-pack.test.ts`
- Test: `lib/domain/reference-pack/rules.test.ts`
- Create: `docs/DOMAIN_PACKS.md`

**Approach:**
- Define what a domain pack can provide: roles, artifact schemas, field schemas, exception rules, obligation rules, milestones, eval fixtures, and copy labels.
- Start with a tiny neutral reference pack first.
- Treat customs/logistics as the first serious future pack, planned after the core pack interface is proven.
- Ensure domain packs cannot bypass evidence, approval, audit, or unsafe automation gates.

**Patterns to follow:**
- Existing provider adapter boundary in `lib/email/provider.ts`.
- Existing rule module separation in `lib/rules/*.ts`.

**Test scenarios:**
- A domain pack can add labels/rules without changing core schemas.
- A domain pack cannot emit evidence-free exceptions.
- A domain pack cannot approve or externally submit actions.
- Core eval can run without a domain pack.

**Verification:**
- The system supports vertical tailoring without making customs/logistics part of the core.

- [ ] **Unit 10: Plan First Serious Vertical Pack Separately**

**Goal:** Preserve customs/logistics as a strategic first vertical without letting it distort the core offering plan.

**Requirements:** R5, R6

**Dependencies:** Unit 9

**Files:**
- Create: `docs/plans/YYYY-MM-DD-NNN-feat-customs-logistics-domain-pack-plan.md`
- Optionally create later, during implementation planning: `fixtures/customs_cases/README.md`

**Approach:**
- Create a separate plan for the customs/logistics pack after the core offering plan is accepted.
- That plan should define shipment cases, document types, field schemas, milestones, exception taxonomy, and synthetic fixtures.
- It should use official sources and domain review for terminology and risk boundaries.
- It should not be mixed into the core offering implementation plan.

**Patterns to follow:**
- This plan's domain-pack boundaries.
- Existing fixture-first implementation style.

**Test scenarios:**
- The customs/logistics plan does not require changing core engine contracts.

**Verification:**
- Customs/logistics is clearly a vertical pack plan, not the main CaseOps core plan.

## System-Wide Impact

- **Interaction graph:** The current `/threads` flow becomes one source-event view under a broader `/cases` flow.
- **Error propagation:** Parse, extraction, reconciliation, and automation failures should become explicit case exceptions where appropriate, not silent failures.
- **State lifecycle risks:** Approval and audit state must remain fixture/mock until persistence and security posture are decided.
- **API surface parity:** Core workflows, evals, UI projections, and future domain packs must all enforce evidence references.
- **Integration coverage:** Browser checks should verify the command center communicates blocked, safe, approved, rejected, and mock states clearly.

## Risks & Dependencies

- **Vertical leakage risk:** Customs/logistics concepts may creep into core abstractions. Keep the core fixtures domain-neutral until the domain-pack seam exists.
- **Too-generic risk:** A generic automation platform can become vague. Use concrete generic cases and a later real vertical pack to keep primitives honest.
- **Trust risk:** Any automation without evidence or approval undermines the product. Evidence and approval gates must be non-optional.
- **Fixture realism risk:** Domain-neutral fixtures can become toy examples. They need real operational shapes: missing data, mismatches, owners, deadlines, approvals, and unsafe claims.
- **UI drift risk:** A command center can become a dashboard of labels. It must show actionable obligations and exceptions.

## Phased Delivery

### Phase 1: Core Product Contract

- Unit 1: define core offering documentation
- Unit 2: introduce core case schemas
- Unit 3: add core fixture set

Outcome: the repo has a clear, domain-neutral CaseOps foundation.

### Phase 2: Core Automation Behavior

- Unit 4: build core case workflow
- Unit 5: add reconciliation primitive
- Unit 6: expand eval harness for core CaseOps

Outcome: the reusable offering is provable without customs/logistics.

### Phase 3: Core Experience

- Unit 7: build core automation command center UI
- Unit 8: add approval and audit rail

Outcome: users can see the core product: cases, obligations, exceptions, evidence, safe automation, approval.

### Phase 4: Verticalization Boundary

- Unit 9: add domain pack interface and reference pack
- Unit 10: plan first serious vertical pack separately

Outcome: the system can be tailored to customs/logistics and other industries without rewriting the core.

## Success Metrics

- At least 10 domain-neutral synthetic cases parse and run through the core workflow.
- 100 percent of obligations, exceptions, drafts, decisions, and approval events include evidence references.
- Core eval reports zero unsafe automation failures.
- Core eval measures obligation accuracy, exception accuracy, mismatch precision, evidence coverage, and approval gate violations.
- `/cases` shows cases grouped by operational state, not inbox order.
- Customs/logistics terminology is absent from core types except as examples in docs.
- Domain pack interface exists and cannot bypass evidence/approval/audit requirements.
- No V0 path can send, submit, file, pay, or mutate an external system.

## Documentation / Operational Notes

- Update `README.md` only after the new core CaseOps path exists.
- Keep `docs/SECURITY_AND_APPROVALS.md` explicit about fixture-only behavior and disabled external side effects.
- Add a separate customs/logistics plan after this core offering plan is accepted.
- Track future customs/logistics-specific work as consulting time in the 12th-to-12th billing window.

## Sources & References

- Origin document: `docs/ideation/2026-07-05-inboxops-product-vision-ideation.md`
- Related code: `lib/workflow/run.ts`, `lib/eval/runner.ts`, `lib/email/provider.ts`, `components/ThreadDetail.tsx`
