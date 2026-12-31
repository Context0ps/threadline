# Threadline agent guide

## Mission

Threadline is a local, measured context runtime for durable AI-agent memory.
It exists to make repeated agent work cheaper **only when the evidence supports
that conclusion**. It must never turn a synthetic token estimate, a small
benchmark, or an unverified model judgment into a universal product claim.

Optimize for a system that a user can install, inspect, test, and trust.

## Product principles

1. **Durable context over transcript replay.** Store useful state outside the
   conversation and retrieve only relevant evidence at answer time.
2. **Explicit policy over hidden magic.** Context budgets, retrieval choices,
   expansion, redaction, prices, and evaluation criteria must be visible in
   code and reports.
3. **Measure, then claim.** Use provider-reported usage for token and cost
   reports. Never use `characters / 4` as API-billing evidence.
4. **Separate setup from recurring cost.** Ingestion is an upfront cost;
   selection and answer context recur per answer. Cost reports must expose the
   break-even point for the named workload.
5. **Quality precedes marketing.** A token reduction is not a quality win. Do
   not call a policy quality-preserving unless it passes the documented gate.
6. **Local-first and auditable.** SQLite state, memory facts, source labels,
   supersession, and events are product features—not implementation details.

## Architecture boundaries

```text
runtime -> memory -> policy -> middleware -> provider -> eval/report
                      ^                         ^
                   CLI / MCP                 plugins
```

- `runtime.py`: SQLite source of truth, versions, events, and append-only fact
  history. Do not put model calls or retrieval heuristics here.
- `memory.py`: typed fact extraction contracts, supersession, provenance, and
  retrieval. Preserve fact history; never overwrite a previous value in place.
- `policy.py`: serialization budgets and redaction. Keep it deterministic.
- `middleware.py`: builds the exact model frame. Do not mutate persisted state
  merely to render retrieved context.
- `providers.py`: provider adapters only. Capture provider-returned usage;
  never log credentials or invent token counts.
- `semantic_eval.py`, `longmemeval.py`, `reporting.py`: evaluation and cost
  accounting. Keep benchmark-only shortcuts out of the runtime.
- `mcp.py`, `cli.py`, `plugins/`: stable end-user interfaces. Additive changes
  are preferred; make output JSON machine-readable.

## Memory requirements

- Facts need stable `subject`, `predicate`, and `value` fields.
- `operation: update` on the same normalized subject and predicate supersedes
  the active fact while retaining the old fact as `superseded`.
- `operation: assert` records an additional active fact. Distinct preferences,
  events, and assistant statements must not be collapsed into one value.
- Preserve provenance: source, source role, extraction operation, confidence,
  and temporal ordering.
- Treat assistant statements carefully: store explicit assertions, confirmations,
  recalls, and concrete recommendations or recorded details, with a short
  evidence quote. Do not store questions, speculation, or generic advice that
  is not about this conversation.
- Retrieval must be bounded, explainable, and return enough metadata to audit
  why a fact was selected or why expansion happened.

## Evaluation and claims

- Every external-model experiment needs a dataset/version, model IDs, prompts,
  policy configuration, seed, provider usage, price-card date, failures, and
  disclosure of judging limitations.
- Same-model judging is useful for iteration but is **not independent quality
  validation**. Label it exactly that.
- Independent judges must use a distinct model ID and a distinct price card.
- Keep one-time ingestion, recurring retrieval, and answer-context cost in
  separate report fields.
- Current release gate: no more than a two-point aggregate accuracy regression
  against full history, with no unexplained multi-session collapse, confirmed
  by repeat trials and independent/human evaluation.
- Current evidence does **not** pass that gate. Do not add “same quality,”
  “quality-preserving,” or universal savings language to README, website,
  plugin metadata, or examples.

## Coding standards

- Python standard library first; add dependencies only with a clear production
  need and update `pyproject.toml`.
- Prefer small, typed functions and dataclasses. Keep provider-specific logic
  behind protocols/adapters.
- Validate inputs at boundaries. Fail safely with actionable errors that never
  include credentials.
- Bound stored fields and rendered context. Preserve deterministic ordering.
- Keep output schemas backward-compatible when practical; document breaking
  changes in the relevant report or README section.
- Do not modify benchmark fixtures or erase historical reports to improve a
  headline result.

## Security and data handling

- Never print, commit, read aloud, or embed `.env` values or API keys.
- The env loader may read only the expected key/value entry; never execute a
  dotenv file as shell code.
- Redact sensitive state keys before provider calls.
- Use `store: false` for OpenAI Responses evaluation calls unless a deliberate,
  documented product feature requires otherwise.

## Required checks

Run these before handing off a change:

```bash
PYTHONPATH=src python3 -W error::ResourceWarning -m unittest discover -s tests -p 'test_*.py'
python3 -m py_compile src/threadline/*.py
```

When changing retrieval, extraction, costs, or benchmark behavior, add a test
for the new invariant and update `docs/evaluation-protocol.md`. Never run a
paid live evaluation without an explicit budget cap and a report output path.

## How to contribute well

Start by reading `README.md`, this file, and `docs/evaluation-protocol.md`.
Make the smallest coherent change, verify it, and report both the win and the
remaining limitation. Threadline is built in public: clarity about what does
not work is as valuable as a feature that does.
