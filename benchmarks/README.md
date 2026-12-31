# Threadline benchmark catalog

Threadline uses three evidence lanes. A benchmark report must state which lane
produced it; the lanes are not interchangeable.

| Lane | Cost | What it measures | What it cannot prove |
| --- | ---: | --- | --- |
| `deterministic` | $0 API | Runtime invariants, source-session retrieval coverage, serialization size, reproducibility | Answer quality, provider tokens, API cost |
| `local-model` | $0 API (local compute) | Answer quality under a pinned local model | OpenAI provider billing or performance |
| `provider` | Budget capped | Provider-reported usage, answer quality, end-to-end cost | Universal savings or general model intelligence |

## Deterministic lane

Run the complete zero-provider-call suite:

```bash
./scripts/run_deterministic_benchmarks.sh
```

It currently runs:

1. `local-memory-regression`: assertion/update history, assistant facts, and
   distinct preference invariants.
2. `longmemeval-retrieval-audit`: all 500 LongMemEval-S cases. It evaluates
   label-free session retrieval against `answer_session_ids` only after
   retrieval, reporting source-session recall and complete-evidence coverage.

The LongMemEval labels must never be given to production retrieval. Serialized
character measurements must never be reported as tokens, billable usage, or
savings.

## Local-model lane

Use `longmemeval-semantic-local` with a pinned Ollama model to test extraction,
semantic retrieval, and final-answer behavior without hosted API charges. It
records Ollama's local evaluation counters and checkpoints each completed case.
Same-model judging is an iteration signal only; a distinct local model reduces
but does not eliminate judge correlation.

## Hybrid lane: local operator, Astra judge

`longmemeval-semantic-hybrid` runs extraction, retrieval, and answers through
Ollama, then sends only the two final answers per case to a separate OpenAI
judge. It checkpoints after every completed case. The reported dollar value
prices **only the Astra judging calls**; it deliberately excludes local machine
cost, energy, and operator time.

```bash
PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-hybrid \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model gemma4:latest --judge-model gpt-6-astra \
  --cases-per-category 1 --retrieval lexical \
  --judge-input-per-million 5.00 --judge-output-per-million 25.00 \
  --price-card-date 2026-10-23 --cap-usd 3.00 --env-file .env \
  --output benchmarks/local-model/gemma4-astra-longmemeval-smoke.json
```

This is independent model judging, not human ground truth. The explicit cap
limits completed-case accounting; keep a budget margin because a case has two
judge requests before its checkpoint is written.

## Registry and benchmark scope

[`registry.json`](registry.json) is the transactional catalog of every claimed
benchmark scenario. It records source, scoring contract, required artifacts,
and evidence boundary. Today only LongMemEval-S is implemented. GSM8K,
TruthfulQA multiple-choice, and BFCL are registered as **planned adapters**;
they must use their canonical deterministic/executable scorers rather than
turning an Astra opinion into a replacement benchmark score.

## External benchmark ideas

- **Headroom-style deterministic proof:** keep representative logs, JSON,
  code-search results, and change histories with exact required facts. Test
  whether Threadline stores, supersedes, and retrieves the required evidence.
  This is a memory-fidelity suite, not a model-QA suite.
- **LongMemEval-S:** the current primary memory dataset. Use the free audit for
  retrieval diagnostics and the provider lane for answer-quality claims.
- **Cavewoman-style two-channel accounting:** report one-time ingestion,
  recurring selection, final answer context, output, and judge separately.
  Never treat a smaller prompt as a lower total bill without those columns.
- **Product case studies:** build three versioned suites—coding continuity,
  support handoffs, and changing operations facts—using executable or exact
  checks whenever possible. They should not be relabelled LongMemEval scores.

## Promotion rules

A result moves from deterministic to public provider evidence only after a
pre-registered live study with provider-reported usage, a distinct judge or
human audit, failures preserved, and cost separated into setup and recurring
components. See [`docs/evaluation-protocol.md`](../docs/evaluation-protocol.md).
