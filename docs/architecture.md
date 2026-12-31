# Architecture

## Why Threadline

Threadline stores durable working state outside the chat transcript, applies an explicit context budget, and records provider-reported token usage so teams can measure a harnessed run against a baseline.

- Smaller prompts on every question: the answering model reads a short list of selected facts, not the transcript.
- Typed facts with sources: subject, predicate, value, confidence, source, and (when extracted by a model) a short evidence quote.
- Updates that keep history: an update replaces the active value without deleting the old one; a recall about an earlier value also retrieves superseded facts.
- Time-aware retrieval in the benchmark pipeline: time-window cues and query cue expansion help find the sessions relevant to a question.
- Reproducible evaluation: each report records models, settings, usage, and a `prompt_hash`.

## Benchmark pipeline

```text
sessions --> chunked fact extraction --> typed fact store
question --> plan time-window cue and cue expansion
         --> BM25 prefilter (about 200 facts, adaptive depth)
         --> model selects relevant facts
         --> verify once more if the selection is weak
         --> answer from selected facts (raw snippets or abstention retry if needed)
```

Sessions can be ingested upfront (`eager`), as new content arrives (`incremental`), or at question time (`lazy`). The default CLI behavior differs from the benchmarked configurations, so use the full commands in [reproduce.md](reproduce.md).

## Context runtime

```text
runtime + policy -> middleware -> provider adapter -> usage record -> eval/report
                       ^
                    CLI / MCP / plugin
```

- **runtime**: versioned SQLite state, optimistic concurrency, audit events, and append-only fact history.
- **memory**: typed facts, explicit replacement of updated facts, and hybrid retrieval.
- **policy**: bounded state serialization and redaction rules.
- **providers**: adapters for OpenAI Responses and local Ollama models.
- **middleware**: builds the context for each turn and records it.
- **evals**: compares baseline and Threadline runs on the same cases.

MCP, the library, and `threadline recall` use a local hybrid retriever (`typed-fact-hybrid-v2`) that makes no model calls. The full benchmark pipeline, including model-based fact selection, currently runs only through the evaluation commands.

To extract facts from text with a model, use `memory-ingest`. It reports usage alongside the facts it wrote. Review extracted facts before relying on them.

```bash
threadline --data-dir .threadline memory-ingest customer-42 \
  "Customer 42 now prefers email updates." \
  --model gpt-6-luna --env-file .env
```

Named flags and experimental options: [configuration.md](configuration.md). Rust v2 plan: [roadmap-rust-v2.md](roadmap-rust-v2.md).
