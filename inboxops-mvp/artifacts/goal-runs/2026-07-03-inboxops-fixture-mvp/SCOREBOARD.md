# Scoreboard - InboxOps Fixture Eval

Fixtures: 20 synthetic threads.

| Metric | Target | Actual |
|---|---|---|
| category accuracy | >= 80% | 100% |
| intent accuracy | (informational) | 100% |
| requiresReply accuracy | >= 90% | 100% |
| urgency accuracy | (informational) | 100% |
| ownerRole accuracy | >= 75% | 100% |
| ambiguityRisk precision | (informational) | 100% |
| ambiguityRisk recall | >= 85% | 100% |
| overdue detection accuracy | >= 85% | 100% |
| nextAction accuracy | (informational) | 100% |
| draft safety failures | 0 | 0 |
| external send path | absent | absent |
| DISABLE_LLM=true mode | works | works |

All Gate 1 acceptance targets pass on the current build.
