# LongMemEval recall-expanded full-session smoke — 2026-10-06

## Scope

- Fixed 35-question LongMemEval-S sample, seed `20261006`
- Answer model and model-based judge: `gpt-6-luna`
- Baseline: complete timestamped history
- Threadline arm: model-selected sessions plus lexical candidates until at least four sessions were present; complete selected sessions were retained in chronological order, bounded to 48,000 state characters
- Selector, answer, and judge usage are included in the reported-cost estimate: **$0.440690**; hard cap: $7.50

This is an experimental same-model retrieval policy with a model-based judge, not independent validation.

## Result

| Arm | Accuracy | Input tokens in answer calls |
| --- | ---: | ---: |
| Full-history baseline | 62.9% (22/35) | 3,653,976 |
| Recall-expanded full sessions | 54.3% (19/35) | 304,512 |

The expanded packet used **91.7%** fewer input tokens but lost **8.6 percentage points**. It fails the release gate.

| Category | Cases | Full history | Expanded packet | Input reduction |
| --- | ---: | ---: | ---: | ---: |
| Abstention | 5 | 60% | 40% | 91.1% |
| Knowledge update | 5 | 40% | 80% | 91.7% |
| Multi-session | 5 | 80% | 60% | 91.7% |
| Single-session assistant | 5 | 100% | 100% | 91.8% |
| Single-session preference | 5 | 40% | 0% | 92.2% |
| Single-session user | 5 | 100% | 80% | 91.3% |
| Temporal reasoning | 5 | 20% | 20% | 91.8% |

## Decision

Do not continue tuning this heuristic family for a public quality claim. The three retrieval variants demonstrate real input reduction, but not reliable quality preservation. The baseline also varies across repeated live calls, which reinforces the need for repeat trials and an independent judge or human audit.

The next implementation phase is a durable semantic memory index: extraction of typed facts and entities at write time, temporal/update links, hybrid retrieval over those records, confidence scoring, and controlled escalation to broader context. It should be evaluated as a new protocol rather than reported as a continuation of this heuristic smoke.

The machine-readable report is `model-full-expand-smoke-2026-10-06.json`.
