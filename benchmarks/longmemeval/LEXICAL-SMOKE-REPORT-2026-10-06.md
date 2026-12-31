# LongMemEval lexical-context smoke — 2026-10-06

## Scope

- Same 35 fixed LongMemEval-S question IDs as the oracle smoke (seed `20261006`)
- Answer and judge model: `gpt-6-luna`
- Baseline: complete timestamped history
- Threadline arm: middleware-assembled state frame containing up to eight sessions, selected with the local `lexical-question-term-v1` policy and bounded to 48,000 serialized characters
- Reported-cost estimate: **$0.405072**; hard cap: $7.50

## Result

| Arm | Accuracy | Input tokens |
| --- | ---: | ---: |
| Full-history baseline | 65.7% (23/35) | 3,653,976 |
| Lexical context packet | 60.0% (21/35) | 334,673 |

The lexical packet reduced input tokens by **90.8%**, but lost 5.7 percentage points of accuracy. It is not ready for a quality-preserving public claim.

| Category | Cases | Full history | Lexical packet | Input reduction |
| --- | ---: | ---: | ---: | ---: |
| Abstention | 5 | 60% | 80% | 91.4% |
| Knowledge update | 5 | 60% | 80% | 90.6% |
| Multi-session | 5 | 60% | 20% | 90.6% |
| Single-session assistant | 5 | 100% | 100% | 91.1% |
| Single-session preference | 5 | 60% | 40% | 91.3% |
| Single-session user | 5 | 100% | 80% | 90.3% |
| Temporal reasoning | 5 | 20% | 20% | 90.5% |

## Engineering conclusion

The runtime, state budget, provider usage capture, and bounded packet behavior are working. The missing product capability is semantic, update-aware retrieval. The first target is multi-session reasoning: a lexical match cannot reliably assemble evidence that is distributed across sessions. The next policy must combine entity/date resolution, recency-aware updates, contradiction handling, and a retrieval-confidence path that can abstain or escalate to a wider packet.

The machine-readable report is `lexical-smoke-2026-10-06.json`.
