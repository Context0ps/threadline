# Local models and earlier experiments

These earlier examples use older configurations. Use [reproduce.md](reproduce.md) for the current results.

To extract facts with a local Ollama model:

```bash
threadline --data-dir .threadline init local-demo
threadline --data-dir .threadline memory-ingest local-demo \
  "Jordan now prefers weekly status updates." \
  --provider ollama --model gemma4:latest
```

## Live evaluation with OpenAI

To use a real OpenAI Responses API run, export `OPENAI_API_KEY` and create an
`OpenAIResponsesProvider`. The runtime records the `usage` returned by the provider;
cost calculations are deliberately supplied through a versioned price configuration,
not hard-coded or guessed.

```bash
export OPENAI_API_KEY='...'
threadline live-eval --model YOUR_OPENAI_MODEL_ID
```

`live-eval` sends stateless Responses API requests (`store: false`) and reports the
input/output tokens returned by the API. It does not print or persist your API key.

## Local Ollama development lane

Threadline also supports local Ollama models for no-hosted-API-cost development
studies. Ollama's `prompt_eval_count` and `eval_count` are recorded as local
runtime telemetry, never as API billing evidence. A local same-model judge is
useful for iteration but is not independent validation.

```bash
threadline --data-dir .threadline init local-demo
threadline --data-dir .threadline memory-ingest local-demo \
  "Jordan now prefers weekly status updates." \
  --provider ollama --model gemma4:latest

threadline longmemeval-semantic-local \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model gemma4:latest --cases-per-category 1 --retrieval lexical \
  --output benchmarks/local-model/gemma4-semantic-smoke.json
```

The local runner checkpoints after every completed case and accepts `--resume`.
Use it to find retrieval and extraction regressions cheaply; use the
independently judged provider study for publishable cost or quality claims.

## Hybrid local Gemma + Astra judging

For a low-hosted-generation-cost quality study, run the workload locally with
Ollama and use Astra only to grade the two final answers per case. This is a
separate-provider judge, with a hard cap and a durable checkpoint. The reported
cost covers Astra grading only, not local machine or energy cost.

```bash
threadline longmemeval-semantic-hybrid \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model gemma4:latest --judge-model gpt-6-astra \
  --cases-per-category 1 --retrieval lexical \
  --judge-input-per-million 5.00 --judge-output-per-million 25.00 \
  --price-card-date 2026-10-23 --cap-usd 3.00 --env-file .env \
  --output benchmarks/local-model/gemma4-astra-longmemeval-smoke.json
```

Pass `--resume` with the exact same study configuration to continue a partial
checkpoint. The broader benchmark catalog, including planned GSM8K, TruthfulQA,
and BFCL adapters, is documented in [`benchmarks/README.md`](../benchmarks/README.md).

## Measurement contract

A publishable comparison should report the model, provider usage fields, price-card date,
prompt/state policy, task fixture version, task success criteria, latency, and failures.
Do not compare different prompts or claim quality without an evaluator.

## LongMemEval smoke benchmark

Threadline includes a budget-capped, reproducible LongMemEval oracle-context smoke. It is deliberately an **upper-bound context-policy experiment**, not a claim that Threadline already provides production retrieval.

```bash
threadline longmemeval-smoke \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model gpt-6-luna --judge-model gpt-6-luna \
  --cases-per-category 5 --cap-usd 7.50 --env-file .env \
  --output benchmarks/longmemeval/smoke.json
```

The runner compares the complete timestamped history with the dataset's ground-truth evidence sessions, records provider usage and a price-card estimate, and stops before the configured cap. Read [the evaluation protocol](evaluation-protocol.md) before interpreting or publishing a result.

## Incremental semantic-memory pilot

The semantic runner extracts each source session in chunks into Threadline's fact
ledger, then answers from recalled active facts. Sessions split into chunks by
a configurable budget; chunks are processed with watermark-based skipping for
idempotent re-runs. A BM25 prefilter selects ~200 facts before the LLM selector;
snippet fallback appends lexical context when premise is weak. Compact extraction
format (array-of-arrays, <=100-char evidence span) targets ~16k output tokens per
case (down from v2's measured ~133k).

v3 reports two answer-time reduction metrics: `answer_time_input_reduction_pct`
(semantic answer input only) and `answer_time_total_reduction_pct` (semantic
answer plus fact-selection input). The total metric reflects recurring per-answer
cost; the answer-only metric remains for comparability with v2.

Three ingestion modes (CLI `--ingest-policy`):
- **eager** (default): all sessions upfront, in chunks. Comparable to prior v3 behavior.
- **incremental**: process new chunks as they arrive (e.g., after each turn).
- **lazy**: at question time, ingest only top-k uncached chunks, then answer.

Lazy ingestion and snippet fallback use the named `bm25-v1` session ranker by
default. Use `--session-ranker overlap-v1` only as a recorded ablation; the
ranker's 500-case label-free recall diagnostic is available without provider
calls.

Cost formula: per chunk `C_chunk = p_in * (T_chunk + T_digest) + p_out * (F_chunk * t_fact)`.
Eager `C_total = sum(C_chunk)`; incremental amortized = cost of new chunks;
lazy = cost of top-k uncached at question time. Break-even reuse `N* = C_ingest_total / (C_baseline - C_semantic)`.

Start with one case per category: every case can include many sessions and
therefore many extraction requests.

```bash
threadline longmemeval-semantic-smoke \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model gpt-6-luna --judge-model gpt-6-luna \
  --cases-per-category 1 --retrieval model --cap-usd 7.50 --env-file .env \
  --output benchmarks/longmemeval/semantic-smoke.json
```

This is a model-assisted pipeline evaluation, not independent proof: the same
model extracts and answers, and judging is model-based. Treat it as an
engineering gate for the semantic-memory path, not launch copy.

## Staged benchmark protocol

Run the free gates before paying for a model study. They make no API billing or
quality claim: the local suite checks memory invariants, while the retrieval
audit uses LongMemEval answer-session labels only to diagnose label-free
session-retrieval recall and serialized context size.

```bash
threadline local-memory-regression \
  --output benchmarks/local-memory-regression.json

threadline longmemeval-retrieval-audit \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --session-limits 1,4,8 \
  --output benchmarks/longmemeval/retrieval-audit.json

threadline longmemeval-session-recall \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --ranker bm25-v1 \
  --output benchmarks/deterministic/results/session-recall-500-bm25-v1.json
```

For the paid holdout and how to resume it, see [reproduce.md](reproduce.md).

For a repeated study, supply a **different** judge model available to your
OpenAI account and enforce the boundary. The runner refuses an equal model ID.

```bash
threadline longmemeval-semantic-smoke \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --model YOUR_ANSWER_MODEL --judge-model YOUR_DISTINCT_JUDGE_MODEL \
  --retrieval model --trials 3 --require-independent-judge \
  --cap-usd 7.50 --env-file .env
```

## Cost-model deliverable

Turn a semantic smoke JSON report into a lifecycle cost projection. It prices
only provider-reported usage using the report's saved price card and separates
one-time ingestion from recurring fact selection and answer context.

```bash
threadline cost-model \
  --report benchmarks/longmemeval/semantic-model-accounted-smoke-2026-10-06.json \
  --volumes 1,7,15,25,100
```

See the [semantic-memory cost model](../benchmarks/longmemeval/SEMANTIC-COST-MODEL-2026-10-06.md)
for the current honest result: setup costs more for short workflows, while
repeated use crosses break-even at a measured workload-specific volume.
