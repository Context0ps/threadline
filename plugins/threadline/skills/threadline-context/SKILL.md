---
name: threadline-context
description: Create and use a bounded, versioned Threadline context session when an agent task has multiple turns, large tool output, or needs a reproducible context and usage evaluation.
---

Use Threadline to keep durable task facts outside an ever-growing conversation transcript.

1. Create a session with `threadline_create_session` before the first context-bearing turn.
2. Call `threadline_get_context` with the current delta. Use the returned two-message frame and retain its version.
3. After extracting durable facts, commit a small complete state object with `threadline_commit_state` and the exact returned version.
4. If the commit conflicts, retrieve a fresh frame; never overwrite newer state.
5. Use `threadline_audit` when explaining a state transition or debugging recovery.

Do not store raw transcripts, credentials, or unbounded tool output in the state. Keep only decisions, concise facts, task status, and bounded recent identifiers. State-budget errors mean the state must be compacted before proceeding.

When reporting benefits, distinguish provider-reported token usage from local estimates. Do not claim savings or quality improvements without an A/B evaluation using the same task fixtures and success criteria.
