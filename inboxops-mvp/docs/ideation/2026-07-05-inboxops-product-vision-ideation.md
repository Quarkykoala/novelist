---
date: 2026-07-05
topic: inboxops-product-vision
focus: missing improvements, product vision, creative direction
---

# Ideation: InboxOps Product Vision

## Codebase Context

InboxOps is a fixture-first Next.js/TypeScript MVP for shared sales and customer inbox accountability. The current app has a deterministic workflow for fixture parsing, normalization, classification, owner ambiguity, SLA evaluation, action item creation, app-internal drafting, and evidence-backed decision logs.

The current product thesis is strong: no important sales or customer email should go unanswered, unowned, or forgotten. The repo correctly avoids real provider auth, provider drafts, and external sending in V0. The current UI proves the workflow exists, but it still reads like classifier output rather than an operational command surface.

Grounding signals:

- The wedge is shared-inbox accountability, especially reply-all ambiguity, owner ambiguity, SLA risk, internal blocker coordination, and evidence-backed decision logs.
- The fixture corpus has 20 cases: 4 ambiguity-risk cases, 3 overdue cases, 9 needs-input/customer-blocked cases, 8 customer-reply draft cases, and 3 noise/internal cases.
- The `fx-016-personal-email-lead` case is important because it shows a personal email can be a real sales lead, but the UI does not yet explain provenance, qualification, or why it should be trusted.
- The eval runner currently reports 100 percent on the fixture set, which means the next product risk is not basic rule correctness. It is whether the product helps an operator make the right next decision quickly and safely.
- There is a visual implementation bug: `app/globals.css` uses `::root` instead of `:root`, so CSS variables are not applied in the browser.

## Ranked Ideas

### 1. Accountability Cockpit, Not Inbox Table

**Description:** Replace the current flat thread list with a work queue organized by accountable failure mode: overdue, owner ambiguous, blocked on internal input, ready for approval, and safe to close. Each row should answer: who owns it, why it is risky, what blocks the customer reply, and what happens next.

**Rationale:** This makes the product instantly legible. InboxOps is not an email viewer; it is the place where unowned work becomes owned. The dashboard should feel like a control room for dropped-ball prevention, not a prettier inbox.

**Downsides:** Requires stronger status prioritization and probably richer row copy. Bad grouping could hide low-priority but important threads.

**Confidence:** 95%

**Complexity:** Medium

**Status:** Unexplored

### 2. Thread Accountability Timeline

**Description:** Add a timeline that reconstructs the operational story: customer asked, internal people were copied, nobody answered, SLA deadline was set, owner was inferred, missing input was detected, draft was blocked or prepared. Each timeline event should cite evidence message IDs.

**Rationale:** The current decision log is technically correct but not emotionally convincing. The product needs to show the chain of accountability in human terms. This is the "why we exist" surface.

**Downsides:** Needs careful copy. If it becomes verbose, it will slow triage instead of clarifying it.

**Confidence:** 92%

**Complexity:** Medium

**Status:** Unexplored

### 3. Internal Blocker Loop

**Description:** Turn missing inputs into explicit internal requests: "Finance owes payment terms", "Ops owes delivery date", "Sales owes pricing", "Owner confirmation needed." Give each request an owner, due time, escalation path, and customer-safe draft state.

**Rationale:** The MVP already detects missing inputs, but the user cannot do anything with them. The real product value is not drafting; it is pushing the internal organization until a safe customer reply becomes possible.

**Downsides:** Persistence becomes more attractive. Even in fixture mode, the state model needs approve/edit/reject/resolve transitions.

**Confidence:** 93%

**Complexity:** Medium to High

**Status:** Unexplored

### 4. Approval Surface With Safety Redlines

**Description:** Build the app-internal approval/edit/reject/mock-send workflow around safety evidence. The draft panel should show forbidden claims, missing inputs, evidence coverage, and why the current draft is safe or blocked. Approval should feel like signing off on a controlled response, not clicking "send".

**Rationale:** Human approval is a core promise, but the UI currently has no approval ergonomics. If InboxOps is trusted software, the approval moment needs to be the trust moment.

**Downsides:** Easy to overbuild. In V0, keep it app-internal and fixture-backed.

**Confidence:** 90%

**Complexity:** Medium

**Status:** Unexplored

### 5. Personal Email And Identity Provenance

**Description:** Expand cases like `fx-016-personal-email-lead` into a provenance/qualification surface: free-email domain but business intent, named company mention, inbox target, confidence, and recommended handling. Do not punish personal email blindly; explain why it is or is not a real lead.

**Rationale:** This is a subtle but valuable insight. Many real early-stage buyers write from Gmail. Generic spam filters and crude lead scoring mishandle this. InboxOps can show "personal address, real buying signal" with evidence.

**Downsides:** Risk of drifting into CRM enrichment. Keep it as routing confidence and evidence, not full lead scoring.

**Confidence:** 84%

**Complexity:** Low to Medium

**Status:** Unexplored

### 6. "What InboxOps Prevented" Demo Mode

**Description:** Add a demo lens that shows the failure avoided for each thread: "This would have sat unowned", "This would have produced an unsafe pricing reply", "This follow-up is already overdue", "This complaint needs escalation." Pair the system output with the avoided business risk.

**Rationale:** This sells the product better than more metrics. The product is about preventing trust and revenue leaks, so the demo should make the leak visible.

**Downsides:** Copy can become gimmicky if it is not grounded in evidence. Use fixture notes and workflow state, not marketing text.

**Confidence:** 88%

**Complexity:** Low

**Status:** Unexplored

### 7. Eval Lab As Product Proof

**Description:** Expose fixture coverage and eval results inside an internal "Eval Lab": ambiguity recall, overdue detection, draft safety failures, coverage by category, and known blind spots. Add hard negative fixtures: misleading personal emails, ambiguous founders, stale threads with partial replies, forwarded attachments, and conflicting internal answers.

**Rationale:** The eval harness is one of the MVP's best assets. Turning it into visible product proof makes the demo credible and keeps future LLM/provider work honest.

**Downsides:** It is an internal builder/admin surface, not the main operator workflow. It should not distract from the cockpit.

**Confidence:** 87%

**Complexity:** Medium

**Status:** Unexplored

### 8. Commitment Memory And Contradiction Guard

**Description:** Track commitments made or requested across a thread: promised dates, pricing terms, documents, security answers, and follow-up commitments. Warn when a draft would contradict prior thread context or make a new commitment without evidence.

**Rationale:** The biggest email risk is not only failing to reply. It is replying with the wrong promise. This moves InboxOps from "workflow triage" toward "trust-preserving coordination" without becoming a CRM.

**Downsides:** Needs richer extraction and likely persistence. For V0, prototype only on synthetic fixtures.

**Confidence:** 82%

**Complexity:** High

**Status:** Unexplored

## Rejection Summary

| # | Idea | Reason Rejected |
|---|------|-----------------|
| 1 | Real Gmail/Outlook sync now | Violates the fixture-first trust boundary and adds provider/security work before workflow proof needs it. |
| 2 | Autonomous external send | Directly conflicts with the product's safety posture and would weaken trust. |
| 3 | Generic AI email assistant positioning | Dilutes the wedge; the differentiator is accountability under ambiguity, not drafting. |
| 4 | Full CRM replacement | Too broad and not necessary to prove shared-inbox accountability. |
| 5 | Broad analytics dashboard | Premature unless tied to concrete missed-reply, owner, SLA, and blocker loops. |
| 6 | Calendar scheduling integration | Useful later, but less important than owner/blocker/approval flow. |
| 7 | LLM-first classifier | The current deterministic/eval-first approach is the right trust base. LLMs should propose, not own final workflow state. |
| 8 | Polished marketing landing page | The app needs a stronger operational surface first. |
| 9 | Complex rule-builder UI | Too early; add more fixture coverage before exposing rule authoring. |
| 10 | Team chat integration | Useful later for blocker nudges, but the app-internal loop should be proven first. |

## Session Log

- 2026-07-05: Initial ideation - 24 candidates considered, 8 survived. Grounded in repo docs, workflow code, fixtures, eval output, and the live `fx-016-personal-email-lead` page.
- 2026-07-05: User clarified the direction: this should become a broader automation system, with Indian customs/logistics as the first vertical. Inbox remains the starting surface because it contains the richest business context, but the core should be portable across industries.

## Refinement: Vertical Automation System

The sharper vision is not "AI for inbox." It is:

> A domain automation system that starts from the inbox because the inbox is where the business truth leaks out first.

For Indian customs and logistics, the product should convert chaotic emails, attachments, portal updates, and stakeholder replies into an operational case file: shipment, parties, documents, obligations, exceptions, approvals, deadlines, portal status, and next actions.

This means the core object should evolve from `EmailThread` to a broader `Case`.

### Core Platform Model

- `Case`: the unit of work, such as a shipment, import clearance, export clearance, customer complaint, insurance claim, vendor onboarding packet, or loan file.
- `Event`: an email, attachment, portal status, uploaded PDF, WhatsApp message, spreadsheet row, API event, or manual note.
- `Artifact`: invoice, packing list, bill of lading, airway bill, bill of entry, shipping bill, certificate, license, checklist, approval note, query reply, or proof of payment.
- `Party`: importer, exporter, CHA/customs broker, freight forwarder, consignee, shipper, carrier, bank, finance team, ops team, customer, customs authority, or partner government agency.
- `Obligation`: a required document, reply, payment, approval, filing, correction, or compliance check.
- `Exception`: mismatch, missing document, unclear owner, customs query, duty pending, payment pending, port/warehouse hold, demurrage risk, expired license, incomplete KYC, or unsafe draft.
- `Automation`: assign owner, request missing input, draft reply, summarize case, generate checklist, reconcile documents, prepare portal data, monitor status, escalate risk, or close case.
- `Evidence`: every extracted field, decision, draft, and task must cite source events/artifacts.

### First Vertical: Indian Customs And Logistics

The first vertical should be a clearance operations command center.

High-value workflows:

1. Build a shipment case automatically from customer/CHA/forwarder email threads and attachments.
2. Extract document facts from commercial invoice, packing list, bill of lading or airway bill, purchase order, IEC/GST details, certificates, and licenses.
3. Reconcile field mismatches across documents before filing or reply: importer name, IEC, GSTIN, HS code, invoice value, currency, quantity, weights, packages, port, country of origin, and document dates.
4. Detect missing documents and route requests to the right party.
5. Track clearance milestones: documents pending, checklist prepared, filed, query raised, duty/payment pending, assessment, examination, out-of-charge/let-export-order style release milestones.
6. Draft safe customer or internal updates with exact evidence and no invented commitments.
7. Escalate deadline and money-risk items such as demurrage, detention, missed cutoffs, query delays, and payment blockers.
8. Preserve an audit trail of who approved what, based on which document version.

### What Should Stay General

The vertical-specific layer should be a domain pack, not the core product.

Core engine:

- ingestion
- case graph
- evidence extraction
- document reconciliation
- obligation/task engine
- approval workflow
- safe draft generation
- audit log
- eval harness
- adapter interfaces

Customs/logistics domain pack:

- shipment case schema
- logistics roles
- customs document types
- field extraction schemas
- mismatch rules
- exception taxonomy
- clearance milestones
- synthetic fixture corpus
- read-only portal/status adapter contracts

Other future domain packs could target insurance claims, healthcare referrals, legal matter intake, construction submittals, procurement onboarding, accounts receivable, or loan processing.

### Updated Ranked Direction

1. **CaseOps Engine:** rename the mental model from `Thread` to `Case`. Inbox is an event source, not the product boundary.
2. **Customs Clearance Pack:** create a synthetic Indian customs/logistics fixture set with shipment cases, documents, parties, milestones, and exceptions.
3. **Document Reconciliation Layer:** make attachments and extracted fields first-class, with mismatch detection across documents.
4. **Exception Automation Queue:** group work by operational blocker: missing doc, mismatch, payment pending, owner unclear, query unanswered, deadline risk.
5. **Evidence-First Drafting:** generate customer/internal updates only from cited case evidence and block unsafe claims.
6. **Approval And Audit Rail:** every filing-prep, document correction, or customer commitment must show approver, evidence, and version.
7. **Domain Pack Architecture:** keep the automation core reusable by loading domain schemas, roles, rules, milestones, and evals as a vertical pack.

### Rejected In This Refinement

| Idea | Reason Rejected |
|---|---|
| Build a generic automation platform first | Too abstract. A sharp customs/logistics vertical will force the right primitives. |
| Stay only as InboxOps | Too narrow. Inbox is the best ingestion wedge, not the end-state system. |
| Integrate directly with government portals immediately | Too risky for V0. Start with synthetic fixtures, read-only/status concepts, and human-approved outputs. |
| Build a full freight-forwarder TMS | Too broad. Focus on exception automation and evidence-backed case coordination. |
| Replace CHA/customs broker judgment | Wrong positioning. The product should make operators faster, safer, and harder to drop work, not pretend to be the licensed expert. |
