# Roadmap: Rust v2 memory engine

Status: planning draft for the public preview. Nothing here is implemented yet.

## Goal

Replace the hottest parts of Threadline's Python memory path with a Rust core
exposed to Python through [PyO3](https://pyo3.rs/), while keeping the existing
CLI, MCP, and evaluation surfaces stable.

The first shippable milestone is **shadow mode**: the Rust engine runs beside
the Python engine, must match Python outputs byte-for-byte on the recorded
fixtures and offline gates, and never becomes the default until that parity
holds.

## Why Rust

- Faster indexing and retrieval over large fact ledgers without changing the
  typed-fact contract.
- Exact, deterministic answers for count, list, and date questions where the
  current LoCoMo gap is largest.
- A single shared memory process that multiple agents can attach to over MCP.

## Planned phases

### 1. Shadow-mode core

- Port fact storage, supersession, and hybrid retrieval (`typed-fact-hybrid-v2`)
  behind a Rust crate.
- Keep SQLite (or an equivalent local store) as the durable source of truth.
- Run Python and Rust on the same inputs in CI; fail on any output mismatch.
- Leave library / MCP / CLI defaults on the Python path until parity is green.

### 2. Exact-answer operators

- Add first-class operators for count, list, and date questions.
- Preserve provenance: every exact answer must cite the facts it used.
- Evaluate on LoCoMo categories that currently trail full history before any
  quality claim.

### 3. Shared memory across agents

- Expose the Rust engine through the existing `threadline-mcp` stdio server.
- Support multiple agent sessions reading and writing one data directory with
  optimistic concurrency already present in the Python runtime.
- Keep redaction and budget policy in the Python layer initially so behavior
  stays reviewable.

### 4. Cutover

- Flip defaults only after shadow-mode parity, offline gates, and a documented
  evaluation protocol update.
- Retain a Python fallback behind an explicit flag for one release cycle.

## Non-goals for v2

- Silent default changes during shadow mode.
- Rewriting evaluation prompts or prompt hashes as part of the port.
- Claiming quality preservation without the documented LongMemEval / LoCoMo
  gates in `docs/evaluation-protocol.md`.

## Success criteria

- Rust shadow output matches Python for remember / recall / inspect and the
  local memory regression suite.
- Count / list / date exact-answer path is covered by fixtures and improves the
  measured LoCoMo gap without changing unrelated defaults.
- MCP clients can share one Threadline data directory across agents without
  corrupting supersession history.
