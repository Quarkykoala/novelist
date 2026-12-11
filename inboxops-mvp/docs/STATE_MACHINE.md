# State Machine

V0 statuses:

- `new`
- `classified`
- `owner_suggested`
- `owner_confirmed`
- `ambiguous_owner`
- `waiting_internal_input`
- `draft_ready`
- `awaiting_approval`
- `approved`
- `sent_mock`
- `follow_up_due`
- `overdue`
- `blocked`
- `closed`
- `noise`

Implemented V0 transitions:

- Non-reply noise/newsletter/spam becomes `noise`.
- Internal-only no-action threads become `closed`.
- Overdue customer-facing work becomes `overdue`.
- Ambiguous reply-all or low-confidence ownership becomes `ambiguous_owner`.
- Missing pricing, delivery date, payment terms, or documents becomes `waiting_internal_input`.
- Safe customer reply drafts become `draft_ready`.

V0 never transitions to real external send. `sent_mock` is reserved for future app-internal demo state only.
