# InboxOps V0 Design System

## Purpose

Operational internal tool for reviewing fixture-only shared-inbox workflow runs. The UI must communicate accountability, risk, evidence, and safety constraints faster than decoration.

## Tokens

- Background: `#f7f8fb`
- Panel: `#ffffff`
- Text: `#172033`
- Muted text: `#667085`
- Border: `#d9dee8`
- Risk: `#b42318`
- Success: `#067647`
- Warning: `#b54708`
- Radius: `12px` panels, `999px` badges
- Spacing: 16px panel padding, 24px page padding, 16px grid gap

## Components

- Panel: single bordered surface for each workflow section.
- Badge: compact status label with no icon dependency.
- Dense table: primary scanning surface for category, owner, SLA, and status.
- Detail sections: messages, classification, owner, SLA/actions, draft, decision log.

## UX constraints

- No landing page or marketing hero.
- No external-send action.
- “Fixture/demo data only,” “External sending disabled,” and “Mock send only” must be visible near dashboard and draft approval context.
- Operational density over decorative nested cards.
- Text wraps in panels and buttons; no overflow-prone fixed content blocks.
