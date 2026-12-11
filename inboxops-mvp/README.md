# InboxOps Fixture-First MVP

InboxOps is an AI coordinator for shared sales/customer inboxes. It turns chaotic shared inboxes into accountable workflows so sales leads, customer queries, and follow-ups never slip through the cracks.

This V0 is fixture-first only. It does not connect Gmail, Outlook, Nylas, Unipile, or any real inbox. It cannot create provider drafts or send external email.

## What is built

- Synthetic email thread fixtures.
- Deterministic normalization, threading, classification, owner ambiguity, SLA, action item, draft, and decision-log workflow.
- Mock/deterministic model adapter boundary.
- Eval runner with acceptance metrics.
- Minimal internal demo UI for fixture data.

## Commands

```powershell
npm install
npm run eval
npm run typecheck
npm run lint
npm run dev
```

Set `DISABLE_LLM=true` to force deterministic-only mode. V0 is designed to work without model keys.

## Safety

- External sending is disabled.
- Provider draft creation is disabled.
- Human approval is required before mock-send state.
- Drafts are app-internal only.
- Fixtures are synthetic and contain no real customer PII.
- Every workflow decision includes evidence message IDs and confidence.

Production Gmail/Outlook access would require least-privilege OAuth scopes, encrypted token storage, audit logs, retention policy, customer approval, and security review. That is intentionally outside V0.
