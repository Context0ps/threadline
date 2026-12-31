# LongMemEval model-selected full-session smoke — 2026-10-06

## Scope

- Same fixed 35-question LongMemEval-S sample and seed (`20261006`) as the earlier runs
- Answer model and model-based judge: `gpt-6-luna`
- Baseline: complete timestamped history
- Threadline arm: `gpt-6-luna` selected up to eight sessions from a bounded timestamped manifest; Threadline preserved the complete selected sessions in chronological order within its 48,000-character state budget
- Selector, answer, and judge usage are included in the reported-cost estimate: **$0.424490**; hard cap: $7.50

The same model participates in evidence selection and answering; the judge is model-based. This is a directional engineering smoke, not independent quality validation.

## Result

| Arm | Accuracy | Input tokens in answer calls |
| --- | ---: | ---: |
| Full-history baseline | 68.6% (24/35) | 3,653,976 |
| Model-selected full sessions | 60.0% (21/35) | 141,279 |

Preserving full selected sessions recovered **three** correct answers over the clipped model-packet run (51.4% → 60.0%) while retaining **96.1%** fewer answer-call input tokens. It still loses 8.6 percentage points against full history and therefore **fails** the quality-preservation gate.

| Category | Cases | Full history | Full selected sessions | Input reduction |
| --- | ---: | ---: | ---: | ---: |
| Abstention | 5 | 60% | 60% | 96.4% |
| Knowledge update | 5 | 80% | 80% | 97.1% |
| Multi-session | 5 | 60% | 20% | 95.5% |
| Single-session assistant | 5 | 100% | 100% | 98.1% |
| Single-session preference | 5 | 60% | 60% | 96.2% |
| Single-session user | 5 | 100% | 80% | 96.6% |
| Temporal reasoning | 5 | 20% | 20% | 93.1% |

## What this establishes

Packet clipping was a material source of loss: a complete selected conversation is better than a few query-ranked turns. But multi-session recall remains the release blocker. The selector usually chose one or two sessions, so it does not reliably retrieve all evidence required for cross-session answers.

The next experiment must add retrieval confidence and controlled expansion: start with the selected full sessions, then widen to additional candidate sessions whenever the selector cannot identify sufficient evidence. It must be evaluated on a held-out sample with an independent judge or human audit before any public accuracy or quality-preservation claim.

The machine-readable report is `model-full-smoke-2026-10-06.json`.
