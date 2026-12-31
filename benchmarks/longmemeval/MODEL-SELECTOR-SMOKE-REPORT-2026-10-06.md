# LongMemEval model-assisted selector smoke — 2026-10-06

## Scope

- Same fixed 35-question LongMemEval-S sample as the previous smoke runs (seed `20261006`)
- Answer model and model-based judge: `gpt-6-luna`
- Baseline: complete timestamped history
- Threadline arm: a `gpt-6-luna` selector chose up to eight IDs from a bounded timestamped session manifest; Threadline then assembled a bounded evidence frame from those sessions
- Selector, answer, and judge usage are included in the reported-cost estimate: **$0.417971**; hard cap: $7.50

This is an experimental same-model retrieval policy, not an independent evaluation: the answer model also selects the evidence, and the judge is model-based.

## Result

| Arm | Accuracy | Input tokens in answer calls |
| --- | ---: | ---: |
| Full-history baseline | 68.6% (24/35) | 3,653,976 |
| Model-selected context packet | 51.4% (18/35) | 72,665 |

The context packet reduced answer-call input tokens by **98.0%**, but lost **17.1 percentage points** of accuracy. It fails Threadline's current release gate and must not be marketed as quality-preserving.

| Category | Cases | Full history | Model-selected packet | Input reduction |
| --- | ---: | ---: | ---: | ---: |
| Abstention | 5 | 40% | 40% | 98.4% |
| Knowledge update | 5 | 100% | 60% | 98.5% |
| Multi-session | 5 | 60% | 20% | 97.4% |
| Single-session assistant | 5 | 100% | 100% | 98.9% |
| Single-session preference | 5 | 60% | 60% | 98.3% |
| Single-session user | 5 | 100% | 60% | 98.4% |
| Temporal reasoning | 5 | 20% | 20% | 96.1% |

## Diagnosis and next experiment

The selector generally returned one to three sessions. That is sufficient for straightforward single-session assistant facts, but it misses prior facts that must be combined or superseded. It also exposes a second loss point: after selecting a session, the current packet retains only query-ranked turns rather than the entire selected conversation.

The next meaningful comparison is therefore **not** another slogan or a looser metric. It is an ablation with: (1) model-selected *full selected sessions*, (2) update-aware chronological packing, (3) confidence-triggered expansion to a wider packet, and (4) a held-out judge or human audit. That experiment should optimize for the existing gate—within two accuracy points of full-history baseline with no unexplained multi-session collapse—before any quality-preserving claim.

The machine-readable report is `model-smoke-2026-10-06.json`.
