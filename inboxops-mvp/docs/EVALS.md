# Evals

Run:

```powershell
npm run eval
```

The runner loads `fixtures/email_threads/threads.json`, runs the full deterministic workflow, compares outputs to expected labels, and prints aggregate metrics plus failure cases.

Gate 1 acceptance targets:

- `requiresReply` accuracy >= 90%
- `ambiguityRisk` recall >= 85%
- `ownerRole` accuracy >= 75%
- `category` accuracy >= 80%
- overdue detection accuracy >= 85%
- draft hallucination failures = 0
- no external send path exists
- deterministic-only mode works with `DISABLE_LLM=true`

Draft safety checks flag missing evidence IDs, customer replies with missing inputs, invented commercial terms, or invented delivery dates.
