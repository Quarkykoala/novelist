# Provider Integration Options

V0 defines provider contracts and stubs only. Real provider behavior is intentionally disabled.

## Gmail

Risks: push watches expire and require renewal; OAuth scopes can trigger verification/security assessment; drafts are sensitive mailbox writes.

## Microsoft Graph

Risks: subscription lifecycle, quota constraints, delta query complexity, and permission governance.

## Nylas / Unipile

Risks: unified APIs reduce engineering effort but introduce vendor trust, compliance, and data-retention dependency.

## V0 rule

All real draft/send methods throw: `External email provider writes are disabled in V0.`
