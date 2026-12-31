# Threadline repeated semantic-memory smoke — 2026-10-06

## Scope

- LongMemEval-S, two deterministic trials, two cases from each of seven categories per trial
- **28 questions total**; seeds `20261006` and `20261007`
- Extraction, fact selection, answering, and same-model grading: `gpt-6-luna`
- Hard total cap: $3.00; reported estimate: **$1.168058**

This is a repeated same-model evaluation, not independent quality validation.

## Aggregate result

| Arm | Correct | Accuracy |
| --- | ---: | ---: |
| Full-history baseline | 24 / 28 | 85.7% |
| Threadline semantic memory | 18 / 28 | 64.3% |

Semantic answers used **10,779** input tokens versus **2,931,207** for full history: **99.63% lower answer-context input**. The run also used 3,120,787 one-time ingestion input tokens and 221,364 fact-selection input tokens.

## Category behavior

| Category | Baseline | Semantic memory | Readout |
| --- | ---: | ---: | --- |
| Abstention | 4/4 | 4/4 | Preserved |
| Knowledge update | 4/4 | 4/4 | Preserved |
| Multi-session | 3/4 | 2/4 | Regression |
| Single-session assistant | 4/4 | 1/4 | Main blocker |
| Single-session preference | 3/4 | 2/4 | Regression |
| Single-session user | 4/4 | 4/4 | Preserved |
| Temporal reasoning | 2/4 | 1/4 | Regression |

## Verdict

The repeated run strengthens two facts:

1. Threadline can drastically reduce the context sent on recurring answers.
2. The current semantic-memory implementation is **not quality-preserving**.

The extraction change improved provenance by recording `source_role` and update intent, but assistant-originated facts are still not retained/retrieved reliably enough. Public messaging should therefore lead with **measured context efficiency for repeated workflows**, while clearly withholding any “same quality” claim.

The machine-readable result is `semantic-repeated-2x2-smoke-2026-10-06.json`.
