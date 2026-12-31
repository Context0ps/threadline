# Configuration

See every option with `threadline longmemeval-semantic-holdout --help` or `threadline locomo-semantic-holdout --help`. Change one flag at a time to compare mechanisms.

## Benchmarked defaults (named flags)

The LongMemEval-S and LoCoMo reproduce commands in [reproduce.md](reproduce.md) use these named options:

- `--session-cue threadline-timewindow-v1`
- `--cue-expansion threadline-cueexpand-v1` with `--cue-weight 0.5`
- `--retrieval-control threadline-verify-v1`
- `--catalog-depth threadline-adaptive-v1`
- `--version-policy threadline-flat-v1` (LongMemEval-S holdout) or `threadline-versions-v1` (LoCoMo holdout)

Library, MCP, and `threadline recall` defaults differ from those benchmarked configurations. Use the full reproduce commands when comparing against published results.

## Experimental options (off by default)

Two options are experimental and off by default:

- `--answer-inference threadline-infer-v1` changes how the answer step handles selected evidence when the premise is incomplete. It requires `--answer-prompt v3b` and `--retrieval model`.
- `--entity-gather threadline-hub-gather-v1` adds up to six active facts related to the question. It requires `--retrieval model`.

Both scored below the default benchmark configuration in their LoCoMo evaluations so far. The reasons for individual settings are recorded in the [evaluation protocol](evaluation-protocol.md).

## Ingest policies

Sessions can be ingested upfront (`eager`), as new content arrives (`incremental`), or at question time (`lazy`). Pass `--ingest-policy` on the evaluation commands. Details are in [architecture.md](architecture.md).
