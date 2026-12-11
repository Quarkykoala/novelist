# Security And Approvals

V0 security posture:

- No real inbox data.
- No OAuth flow.
- No provider tokens.
- No external sending.
- No provider draft creation.
- Drafts are app-internal only.
- Human approval is required before any future mock-send state.
- Decision logs include evidence message IDs and confidence.

Future production access must add least-privilege OAuth scopes, encrypted token storage, audit logs, retention controls, customer consent, and security review before touching provider inboxes.
