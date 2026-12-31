# LongMemEval oracle-context smoke — 2026-10-06

## Scope

- Dataset: `longmemeval_s_cleaned.json` (500-instance LongMemEval-S release)
- Sample: 35 cases, deterministically stratified with seed `20261006` (five per published type plus five abstention cases)
- Answer and judge model: `gpt-6-luna`
- Cost card: $0.10 / 1M input tokens and $0.50 / 1M output tokens, 2026-10-06
- Hard run cap: $7.50; reported actual cost: **$0.3895656**

## Result

| Arm | Accuracy | Input tokens |
| --- | ---: | ---: |
| Full-history baseline | 71.4% (25/35) | 3,653,976 |
| Oracle evidence packet | 74.3% (26/35) | 172,862 |

The oracle packet used **95.3% fewer input tokens**. It was not uniformly better: it lost accuracy on multi-session and preference questions in this small sample.

| Category | Cases | Full history | Oracle packet | Input reduction |
| --- | ---: | ---: | ---: | ---: |
| Abstention | 5 | 40% | 100% | 94.5% |
| Knowledge update | 5 | 80% | 80% | 94.5% |
| Multi-session | 5 | 80% | 60% | 93.0% |
| Single-session assistant | 5 | 100% | 100% | 98.2% |
| Single-session preference | 5 | 80% | 40% | 96.4% |
| Single-session user | 5 | 100% | 100% | 96.6% |
| Temporal reasoning | 5 | 20% | 40% | 93.6% |

## What this supports

This is evidence that a small, selected evidence packet can preserve or improve answer quality on this sample while drastically reducing input volume.

## What it does **not** support

It does not prove Threadline has production retrieval, universal savings, a quality improvement, or a canonical LongMemEval leaderboard score. `answer_session_ids` are benchmark ground truth; production Threadline does not yet choose those sessions automatically. The PASS/FAIL judge was GPT-6 Luna, not LongMemEval's canonical evaluator configuration.

The full machine-readable rows, prompt contract, and provider-reported usage are in `smoke-2026-10-06.json`.
