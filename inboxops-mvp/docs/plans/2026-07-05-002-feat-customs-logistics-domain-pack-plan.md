---
title: "feat: Customs/Logistics Domain Pack (reference vertical)"
type: feat
status: planned
date: 2026-07-05
depends_on: "2026-07-05-001-feat-core-caseops-offering-plan.md"
---

# Customs/Logistics Domain Pack Plan

**This plan is created as required by Unit 10 of the core CaseOps plan.**

It must be executed *after* the core (Units 1-9) is stable and evaluated.

## Goals (after core is done)
- Define shipment/clearance Case schema extensions in the pack.
- Indian customs specific artifact types (BoE, SB, etc.), roles (CHA, IEC, etc.).
- Reconciliation rules for HS code, value, weight, IEC/GST mismatches.
- Milestone model for clearance (filed, assessed, examined, out-of-charge).
- Synthetic fixture corpus for customs cases (no real docs).
- Domain pack evals that extend core gates.
- Read-only status concepts (no real portal calls in V0 of pack).

## Constraints (from core plan)
- Must not bypass evidence, approval, or core eval.
- All extensions via pack interface.
- Fixture first.
- Command center UI remains core, pack can add specific views later.

## Files (to be created in separate run)
- lib/domain/customs/schemas.ts
- lib/domain/customs/rules.ts (mismatch, milestone)
- fixtures/customs_cases/cases.json (synthetic)
- lib/domain/customs/fixture-provider.ts
- Extend core eval or separate pack eval.
- Optional: update docs/CORE_OFFERING.md or add pack example.

## Order
1. Implement after core Case + evals + UI command center are proven.
2. Keep all safety.
3. Produce its own FINAL.md / SCOREBOARD when done.

See core plan for full rationale: customs is proving ground but must not define the core.

This doc serves as the "plan first serious vertical pack separately" deliverable.