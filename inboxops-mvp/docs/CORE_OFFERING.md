# CaseOps Core Offering

**Core promise:** Turn messy business communication and artifacts into evidence-backed cases, obligations, exceptions, approvals, and safe automations.

The product is a reusable **CaseOps automation core**. Inbox is the first (and currently only) ingestion wedge because it contains the richest business context, but it is not the product boundary.

## The Core Object: Case

The unit of work is a `Case`, not an `EmailThread`.

A Case groups:
- Parties (internal and external)
- Entities
- Artifacts (documents, spreadsheets, portal snapshots)
- Extracted facts
- Messages / events
- Obligations
- Exceptions
- Decisions
- Approvals
- Timeline

## The Eight Core Modules

### 1. Business Context Ingestion
Collect signals from multiple sources:
- Emails
- Attachments
- Manual notes
- Uploaded documents
- Spreadsheets
- Portal/status snapshots
- Future APIs

Outputs normalized `Events` and `Artifacts`.

### 2. Case Graph
Assemble related events and artifacts into a durable `Case` with the elements listed above.

### 3. Evidence Layer
**Mandatory.** Every extracted fact, obligation, exception, recommendation, draft, and decision must cite its sources:
- source event
- source artifact
- source field
- source message
- source attachment
- source timestamp

No opaque AI output. Trustable automation only.

### 4. Obligation Engine
Detect what is owed and by whom:
- Missing information
- Missing document
- Owner assignment
- Approval required
- Payment required
- Reply required
- Correction required
- Deadline due

Outputs accountable work items.

### 5. Exception Engine
Detect when a case cannot safely advance:
- Mismatched facts
- Missing inputs
- Unclear owner
- Stale response
- Conflicting internal answers
- Unsupported commitment
- Deadline risk
- Blocked approval

Outputs an exception queue that operators can clear.

### 6. Safe Automation Layer
Prepare actions while keeping humans in control:
- Internal nudges
- Customer updates
- Approval summaries
- Handoff summaries
- Document checklists
- Status summaries
- Next-action recommendations

All outputs are evidence-backed and blocked when unsafe.

### 7. Approval And Audit Rail
Record human decisions with full context:
- Who approved
- What they approved
- What evidence was visible at the time
- What changed
- What was rejected
- What remains blocked

Produces a reviewable audit trail.

### 8. Domain Pack System
The same core is tailored to industries via domain packs that supply:
- Roles
- Artifact types
- Field schemas
- Exception taxonomy
- Obligation rules
- Milestone rules
- Fixture corpus
- Eval expectations

Vertical specialization without rewriting the core.

## Key Invariants (V0 and beyond)

- **Core before vertical**: The reusable CaseOps engine is defined and proven first.
- **Evidence is mandatory**: No fact or decision is valid without citations.
- **Automation is bounded**: The system prepares, routes, blocks, summarizes, and drafts. It does **not** externally submit, send, pay, or file.
- **Domain packs are extensions**: They configure and extend; they cannot bypass core safety, evidence, or eval contracts.
- **Fixture-first and synthetic** (V0): No real customer data, no provider writes, no external sends.
- **Command center UI**: The primary surface shows cases grouped by obligations and exceptions, not a raw inbox table.

## Positioning

This is not:
- A generic AI email assistant
- An email client
- An autonomous sender
- A full CRM / TMS / ERP replacement

It is the coordination and accountability layer that sits on top of communication and artifacts to make operational work harder to drop and safer to advance.

## Relationship to Current InboxOps MVP

The existing deterministic thread pipeline (normalization, classification, owner ambiguity, SLA, action items, drafts, decision logs) is the first implementation of ingestion + evidence + obligations + safe automation for the email wedge. It will be generalized into the CaseOps core.

Inbox remains valuable as the data-rich starting point. The product graduates from `EmailThread` to `Case`.