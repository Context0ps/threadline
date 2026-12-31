# Threadline evaluation protocol

## What we can claim

Threadline can claim a measured input-token reduction and task result for a named model, dataset version, context policy, and evaluation protocol. It cannot claim universal savings, universal accuracy, or that it improves model intelligence.

## Staged benchmark gates

Before a paid study, run two zero-provider-call gates:

1. `local-memory-regression` covers fact assertion, update supersession,
   history retrieval, assistant-originated facts, and coexisting preferences.
   It is deterministic behavior coverage, not a quality or token benchmark.
2. `longmemeval-retrieval-audit` runs all 500 LongMemEval-S records locally.
   It compares label-free lexical session retrieval with LongMemEval's
   answer-session labels after retrieval. Report session recall, full-answer
   session coverage, and serialized character reduction; never call those
   character counts API tokens or savings.

The first paid release gate is the 70-case stratified semantic-memory holdout:
10 cases per each of the seven LongMemEval-S categories. It must use a distinct
judge model, explicit answer and judge price cards, a hard cap, a fresh report
path, and provider-reported usage. Its pre-registered quality gate is no more
than a two-point aggregate accuracy regression against full history, with every
category regression investigated. Passing this gate supports only the named
study claim; it does not establish universal savings or model-quality gains.

The holdout checkpoint is atomically rewritten after each completed case. A
partial report is analytical evidence for its completed rows only: it must show
`status: "running"`, completed-case count, provider-reported cost, and the
same disclosure as the final report. Resuming requires the same dataset,
models, selection policy, price cards, sampling configuration, planned case
count, and checkpoint path. The cap may increase, but it never excludes cost
already recorded in the checkpoint. Changing any other setting starts a new
study rather than mixing evidence.

## Hybrid local-operator studies

For cost-controlled iteration, Threadline may use an Ollama model as the
operator and a distinct OpenAI model such as Astra as the judge. The operator
performs extraction, retrieval, baseline answering, and semantic answering
locally. The judge receives the two final candidate answers and performs
PASS/FAIL grading. Such reports must identify both providers and models, use a
hard Astra budget cap, checkpoint every completed case, and state that the
reported dollar cost includes **judge API use only**. Local runtime token
counters, electricity, and hardware amortization are not API billing.

GSM8K, TruthfulQA multiple-choice, and BFCL should retain their canonical
numeric, label, or executable validators. An LLM judge can audit ambiguity,
but it cannot replace those validators or turn a model-capability benchmark
into evidence of memory quality without a documented context-retention setup.

## LongMemEval oracle smoke

The initial smoke uses LongMemEval-S / `longmemeval_s_cleaned.json` and a stratified sample across its published long-term-memory categories. It compares:

1. Full-history baseline: all timestamped sessions are supplied to the model.
2. Oracle evidence packet: only `answer_session_ids` supplied by LongMemEval are passed through Threadline's bounded state frame.

The second arm is **not production retrieval**. It is an upper-bound test of whether Threadline can preserve answer quality when an explicit context policy selects the right evidence. Any report must say this plainly.

## Sponsor-ready scorecard

Every report includes: dataset and commit/version, random seed, sampled question IDs, model and judge model, prompt templates, policy budget, provider-reported usage, price-card date, accuracy by category, p50/p95 latency, failures, and total cost.

## Three product case studies

1. **Coding agents:** task plan, accepted decisions, constraints, and verification results persist between tool-heavy turns. Measure task completion, input tokens, and correction turns.
2. **Support / customer success:** an account’s current issue, preferences, and promised follow-up survive handoffs. Measure resolution accuracy, abstention safety, and cost per solved case.
3. **Research / operations copilots:** source-backed decisions, changing facts, and next actions remain current over days. Measure update accuracy, citation fidelity, and stale-context regressions.

These are separate end-to-end suites, not relabelled LongMemEval results.

## Current decision gate

The first label-free lexical baseline reduced LongMemEval-S smoke input tokens by 90.8%, but fell from 65.7% to 60.0% accuracy on the fixed 35-case sample. An experimental same-model selector with clipped turns reduced answer-call input tokens by 98.0%, but fell from 68.6% to 51.4%. Preserving complete selected sessions improved that arm to 60.0% accuracy at a 96.1% reduction, but still failed the quality gate. Neither may be presented as quality-preserving.

Recall expansion to four sessions was also tested and fell from 62.9% to 54.3% while reducing answer-call input tokens by 91.7%. This ends the heuristic-packet tuning phase: it is not a credible route to a public quality-preservation statement.

Retrieval improvement remains the release blocker. The next measurable gate is no more than a 2-point aggregate accuracy regression against the full-history baseline, with no unexplained multi-session collapse. The next architecture must be a semantic memory index with typed facts, entity/date links, explicit updates, hybrid retrieval, and confidence-triggered escalation. It requires repeat trials and a held-out judge or human audit before public quality claims.

## Incremental semantic-memory pilot

The first seven-case pilot implemented that architecture: every source session
was extracted once into typed facts, updates superseded active facts, and a
model selected facts from the local ledger at answer time. It achieved 71.4%
(5/7) against a 100% (7/7) full-history baseline while cutting final answer
input by 99.76%. It failed knowledge-update and assistant-fact cases, so it is
promising architecture evidence—not a quality claim. The one-time ingestion
cost and per-answer selection cost are reported separately in the pilot report.

The companion cost model projects short- and long-term lifecycle cost from the
same provider-reported usage. It must always disclose its price-card date,
workload scope, break-even volume, and the pilot's unresolved quality gap.

The repeated 28-case same-model study confirmed the quality gap at a broader
scope: 64.3% semantic-memory accuracy against an 85.7% full-history baseline.
It preserved abstention, knowledge updates, and single-session user facts, but
failed most assistant-originated facts. This is the current release blocker.

The v2 retention run matched that slice at 85.7% (24/28) for both arms. It is
same-model grading, not independent validation. The quality came from keeping
distinct assertions, assistant evidence, dates, and superseded history. The
selector was shown the entire ledger: about 1,012 active facts and about
81,000 selection-input tokens per question. Recurring selection plus answer
cost about $0.0083 against a $0.0105 full-history answer, so break-even stayed
near 971 reuses. v2 is a quality result on this sample and a quality-first
cost configuration.

A 48-fact lexical shortlist was measured on the same slice and is not the
current selector. Semantic accuracy fell from 85.7% (24/28) to 57.1% (16/28).
Preferences fell to 0/4 and multi-session reasoning to 1/4, while every
question still filled the 48-candidate cap. The selector again receives the
full dated ledger, which is the v2 configuration that matched the baseline on
this sample. That match remains same-model grading, not independent validation,
and the ingestion-heavy cost profile is unchanged.

## v3 protocol hardening

The v3 selector and answer protocol adds:

1. **Premise verification**: The answer model checks that every entity, qualifier,
   quantity, time, and location in the question is supported by evidence. If
   any is unsupported or differs (e.g., question asks about a 30-gallon tank
   but evidence mentions only a 20-gallon tank, or table tennis vs tennis),
   the model must abstain rather than substitute near matches.

2. **Selector premise verdict**: The fact selector returns a JSON object with
   `{"ids": [...], "premise": "supported|partial|unsupported", "missing": [...]}`.
   The premise verdict and missing elements are stored per row for analysis.

3. **Entity fidelity**: Facts now include optional `entity`, `qualifier`, and
   `value_kind` fields. The extraction system instructs "never shorten a named
   entity; keep modifiers" to preserve distinctions like "table tennis" vs
   "tennis" or "30-gallon tank" vs "20-gallon tank".

4. **Versioned facts with supersedes**: When an `assert` or `update` creates a
   new fact that supersedes a prior value, the new fact links to the prior via
   `supersedes` and the prior remains as history rather than being deleted or
   overwritten. The catalog and prompts show dated chains (e.g., "Paris (2024-01-01)
   -> Berlin (2025-06-01)") and instruct models to choose by the asked time.

5. **Prompt-hash validation**: Resume checks that extraction, selector, answer,
   and judge prompts have not changed. A hash mismatch refuses resume.

6. **Two reduction metrics**: `answer_time_input_reduction_pct` (semantic answer
   input only, matching v2) and `answer_time_total_reduction_pct` (semantic
   answer plus fact-selection input together). The total metric reflects the
   recurring per-answer cost; the answer-only metric remains for comparability.

7. **Cap projection**: Before each case, if `spent + 1.5 * mean_row_cost > cap`,
   the runner stops and writes a final report with `status: "stopped_at_cap"`
   rather than raising an error that discards the partial work.

8. **By-category accuracy**: Reports include per-category accuracy for both arms
   (baseline and semantic) to diagnose category-specific regressions.

The v3 selection label is `incremental-typed-fact-model-v3` (or `lexical-v3`).
v3 rows store `selected_fact_ids`, `semantic_context_rendered` (or its hash and
char count for large contexts), `selector_premise`, `selector_missing`, and
`latency_ms`.

## P2 optimization and chunking

P2 adds deterministic prefiltering, snippet fallback, leaner extraction, and
incremental chunked ingestion to address cost and accuracy gaps from v3 holdout.

### P2a: BM25 prefilter

Before the LLM selector sees the full ledger, a deterministic BM25-style scorer
(pure Python, no new dependencies) ranks facts by unigram+bigram overlap with
the question, with no 3-letter-word cutoff. Entity exact/partial match adds a
boost. The prefilter expands every hit to its full `supersedes` chain and all
same-key facts, then applies type quotas: preference facts for preference-style
questions, superseded facts for temporal questions. The top ~200 facts (config)
go to the LLM selector. If the top score is below a threshold, the prefilter
falls back to the full ledger. Per-row metadata: `prefilter_size`, `prefilter_top_score`,
`prefilter_fallback`.

Offline tests show preference and multi-session fixtures survive the prefilter,
avoiding the earlier 48-fact shortlist regression (preferences 0/4, multi-session 1/4).

### P2b: Snippet fallback

When the selector premise is `partial` or `unsupported`, or the prefilter fell
back, or the question type is temporal/multi-session, the runner appends
`longmemeval.lexical_packet(item, 4, ~30k chars)` to the answer state, staying
within the 48k `max_state_chars` budget (facts first, snippets truncated to fit).
Per-row: `snippet_fallback_fired`, `snippet_fallback_reason`.

### P2c: Leaner extraction

The extraction prompt now requests a compact JSON array-of-arrays format:
`[[subject, predicate, value, source_role, operation, turn_index, evidence_span, entity, qualifier, value_kind], ...]`.
`turn_index` (0-based) plus a <=100-char `evidence_span` replace the 400-char
evidence quote. Target: reduce extraction output tokens from ~133k (v2 measured)
to ~16k per case. The parser stays backward-compatible with the old object format.
Per-session caps (<=15 user facts, <=5 assistant facts; assistant only when concrete)
and near-identical-value deduplication per key reduce redundant storage.

### P2d: Incremental chunked ingestion

Ingestion becomes a resumable, append-only pipeline. Sessions (and over-long
sessions) split into chunks by a configurable token/char budget. Chunks process
in chronological order. A per-ledger watermark (SQLite `ingestion_watermarks`
table: `session_id`, `source_session_id`, `chunk_index`, `content_hash`) tracks
what's been ingested. Re-running only processes new or changed chunks (idempotent,
hash-based skip).

Before each chunk, a SHORT digest of active keys (subject/predicate/entity +
latest value + date, capped at top-N keys most relevant to the chunk via the
same lexical scorer) passes to the extractor so `update`/`supersedes` can link
across sessions without re-reading the full ledger. A deterministic post-pass
links facts clustering on normalized `entity + predicate/value_kind` when the
extractor didn't.

Three ingestion modes (CLI `--ingest-policy`):
- **eager** (default): all sessions upfront, in chunks. Current v3 behavior for comparability.
- **incremental**: process new chunks as they arrive (e.g., after each conversation turn).
- **lazy**: at question time, ingest only the chunks the lexical session retriever
  ranks in top-k that aren't ingested yet, then answer. Remaining chunks can be
  backfilled later.

Parallelism: parallel extraction within a chunk window where safe; writes and
linking stay chronological.

#### Cost formula

Per chunk: `C_chunk = p_in * (T_chunk + T_digest + T_prompt_overhead) + p_out * (F_chunk * t_fact)`
where `p_in`, `p_out` are input/output prices per million tokens, `T_chunk` is
chunk input tokens, `T_digest` is digest tokens, `F_chunk` is facts extracted,
and `t_fact` is tokens per fact in compact format (~15-20).

- **Eager**: `C_total = sum(C_chunk)` over all chunks
- **Incremental amortized**: cost per new turn = `C` of new chunks only
- **Lazy**: cost at question `q` = `C` of top-k uncached chunks

Break-even reuse `N* = C_ingest_total / (C_baseline_answer - (C_select + C_semantic_answer))`
per memory.

Reports store per row: `chunks_processed`, `chunks_skipped` (cached), `ingestion_tokens`
by chunk, `digest_tokens`, and projected eager/incremental/lazy cost using measured
token counts. The protocol includes `ingest_policy`, `use_prefilter`, `use_snippet_fallback`.

Do not fabricate measured numbers. Fixture-based tests validate chunker boundaries,
watermark skip, cross-session linking, digest capping, lazy policy behavior, cost
formula math, prefilter quotas, snippet fallback triggers, and compact parsing.

## LoCoMo study

LoCoMo (Maharana et al., ACL 2024; `snap-research/locomo`, file `data/locomo10.json`)
contains 10 long two-person conversations (272 sessions, 5,882 turns) with 1,986
questions in five categories: single-hop, multi-hop, temporal, open-domain and
adversarial. Threadline ingests each conversation once and answers all its
questions against that memory, so the study measures the build-once,
query-many pattern that LongMemEval-S does not.

Download (not committed; `benchmarks/locomo/*.json` is gitignored):

```bash
mkdir -p benchmarks/locomo
curl -fsSL -o benchmarks/locomo/locomo10.json \
  https://raw.githubusercontent.com/snap-research/locomo/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json
PYTHONPATH=src python3 -m threadline.cli locomo-dataset-audit \
  --dataset benchmarks/locomo/locomo10.json --output reports/locomo-dataset-audit.json
```

The headline is judge accuracy on the four non-adversarial categories (1,540
questions), the same scope Mem0 and Zep report; the adversarial category is
reported separately. Token F1 uses the official LoCoMo scorer port. Our judge is
a strict PASS/FAIL grader, so our accuracy is not directly comparable with
Mem0's "LLM-as-a-Judge" J score. Ingestion cost is reported once per
conversation, together with amortized cost per question and the break-even
question count.

Gates: quick (10 per category, 50 questions) requires no category to lose more
than one case against the full-history baseline; full (all 1,986) requires the
headline delta ≥ −2 points. Results recorded here must state the
`prompt_hash`, dataset sha256 and any non-default Threadline mechanism.

## Decision log

This section records behavior changes, flags, and removal conditions for
features added to address specific observed failures. Each entry names the
problem, the change, the config flag, how to ablate, and what would make us
remove it.

### Abstention-consistency retry (2026-10-21)

**Problem**: Three 7-case failures (2698e78f knowledge-update, 70b3e69b
single-session-assistant, 19b5f2b3 single-session-user) showed `selector_premise=supported`
with >= 1 selected fact, but semantic answer abstained ("does not mention...").
Snippet fallback didn't fire because it only triggered on
`partial/unsupported/temporal/multi` premises, not `supported`.

**Change**: When semantic answer abstains AND `selector_premise` in
{`supported`, `partial`} with >= 1 selected fact, retry exactly once with
lexical snippet fallback appended to rendered context. Record initial and retry
answers; final answer is the retry. Cost and tokens counted for both.

**Flag**: `--abstain-retry` (default on, ablatable with `--no-abstain-retry`)

**Ablation**: Run with `--no-abstain-retry` to compare accuracy and cost.

**Removal condition**: If retry fires on >25% of cases or if retry accuracy
equals initial accuracy across >= 70 holdout cases, the premise/abstention
detector is miscalibrated—revise premise rules or abstention criteria instead.

**Protocol fields**: `abstain_retry` (bool), row fields `answer_abstained`,
`fallback_retry_fired`, `semantic_context.initial_answer`,
`semantic_context.retry_answer`, `semantic_context.retry_input_tokens`,
`semantic_context.retry_output_tokens`, `judging.retry`.

### Answer prompt calibration (2026-10-21)

**Problem**: Same three regressions showed facts that supported the question's
subject (e.g., "see Dr. Smith weekly") but answer abstained on paraphrased
wording (e.g., "is Dr. Smith your therapist"). Strict entity/attribute matching
caused over-abstention when exact question wording absent.

**Change**: Versioned answer prompts. v3a (original): strict entity/attribute
match required. v3b (calibrated): abstain only when no selected fact or snippet
bears on question's subject; answer when a fact supports it even if exact
wording differs. Preserve false-premise abstention (e.g., "table tennis" vs
"tennis" must still abstain).

**Flag**: `--answer-prompt {v3a,v3b}` (default v3b)

**Ablation**: Run with `--answer-prompt v3a` to compare strict vs calibrated.

**Removal condition**: If v3b increases false-positive answers (answers when
evidence doesn't support) by >= 5 points on holdout, or if v3b accuracy equals
v3a across >= 70 cases, the calibration doesn't help—revise selector premise
logic or entity extraction instead.

**Protocol fields**: `answer_prompt` (str), `prompt_hash` now varies by version
(v3a/v3b not resumable together).

**Fixtures**: Generic tests for supported-but-paraphrased (should answer) and
false-premise (should abstain).

### Within-case parallel ingestion (2026-10-21, implemented)

**Problem**: 7-case wall time was 1190s (~20 min) with `--workers 7`, but
per-case latency was 470-1180s. Serial ingestion within each case became the
bottleneck when case-level parallelism was high. Rate-limit retries (429s) not
tracked, making it unclear if latency rose from work or contention.

**Change**: Implemented `--ingest-workers M` (default 1) to extract
sessions/chunks concurrently within a case, with deterministic upsert order by
session index. Added shared global concurrency limiter `--max-inflight K` (default
16) across all case workers and ingest workers (process-wide semaphore) to prevent
rate-limit storms. Provider retry/backoff logic reused. Parallel execution uses
ThreadPoolExecutor; results collected in index order for determinism.

**Flags**: `--ingest-workers M` (default 1), `--max-inflight K` (default 16)

**Ablation**: Run with `--ingest-workers 1 --max-inflight 999` to compare
serial vs parallel ingestion. Run with `--workers 1` to measure single-case
latency without parallelism overhead.

**Removal condition**: If parallel ingestion doesn't reduce median case latency
by >= 20% on >= 10-case runs, or if retry storms (>= 10% of requests hitting 429)
still occur with `--max-inflight 16`, the limiter is misconfigured—tune semaphore
size or add per-provider rate windows instead.

**Protocol fields**: `workers` (int), `ingest_workers` (int), `max_inflight` (int),
`retry_count_429` (run total and per completed case).

**Tests**: Deterministic fact ordering with random sleeps (1 vs 4 workers),
global inflight limiter never exceeds K, serial vs parallel modes produce identical
results (3 tests, 84 total).

### Parallel persistence and lazy chronology correction (2026-10-21)

**Problem**: The first within-case parallel implementation performed extraction
and SQLite-backed memory writes in the same worker. Sorting usages after the
workers completed did not make fact IDs or supersedes chains deterministic.
It also silently changed lazy-session fallback chronology from position in the
lazy list to position in the full history.

**Change**: Workers now run model extraction only. The main thread persists
each session and chunk in source order, then links facts after all writes.
Lazy studies retain `lazy-list-v1` observed ordering; that policy is recorded
as `lazy_observed_order` in the protocol and checkpoint compatibility check.

**Removal condition**: Replace `lazy-list-v1` only with an explicit,
documented chronology policy and a fresh benchmark series. Do not silently
resume an existing lazy checkpoint across chronology policies.

### BM25 session ranker (2026-10-21)

**Problem**: LongMemEval case `6b7dfb22` placed its gold session
`answer_f6502d0f` ninth with overlap-v1, so lazy ingestion and snippet fallback
never saw the relevant painting context.

**Change**: `bm25-v1` ranks full session text with documented stopword removal,
light suffix stemming, per-haystack IDF, and recency tie-breaking. On the frozen
500-case offline diagnostic it reaches 89.2% all-session coverage at top 8,
versus 77.4% for overlap-v1; the named case moves from rank 9 to rank 1.

**Flag**: `--session-ranker {overlap-v1,bm25-v1}`; semantic commands default
to `bm25-v1`.

**Ablation**: `--session-ranker overlap-v1`.

**Removal condition**: Replace only with an embedding or hybrid ranker that
beats bm25-v1's 89.2% all@8 on the same frozen offline diagnostic.

**Protocol fields**: `session_ranker`, per-row `lazy_ingested_sessions`, and
the sampling `seed`. Checkpoint resume rejects a different ranker.

### Preference trigger v2 (2026-10-21)

**Problem**: The original preference quota was effectively limited to questions
that literally said “prefer,” “like,” “favorite,” or “want.” LongMemEval-S
preference questions more often ask for recommendations, tips, ideas, advice,
or resources, so the quota did not reserve relevant user preferences before
the BM25 cutoff.

**Change**: `v2` expands the named, case-insensitive trigger to advice-request
language and excludes questions about prior assistant statements (for example,
“what did you recommend?”). When it fires, the prefilter reserves its existing
preference quota before lexical selection. It does not change quota sizes,
prompts, extraction caps, session ranking, or lazy-session count.

**Flag and ablation**: `--preference-trigger {v1,v2}` defaults to `v2`; use
`--preference-trigger v1` for the pre-change ablation.

**Removal condition**: Remove `v2` if the registered 70-case holdout shows no
preference-category gain versus `v1` and shows any regression in another
category.

**Protocol fields**: `preference_trigger` and per-row
`preference_quota_fired`. The compatibility hash and checkpoint resume key
include the trigger version, so runs using different policies cannot mix.

Run the zero-provider-call coverage audit with:

```bash
PYTHONPATH=src python3 -m threadline.cli longmemeval-preference-trigger-audit \
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \
  --output benchmarks/deterministic/results/preference-trigger-audit-500.json
```

### Threadline v4: pipeline and store refactor (2026-10-23)

The evaluation runtime now exposes named plan, candidates, rank, select,
verify, and answer stages, plus a store facade for session provenance and
cross-episode entity lookup. The default pipeline and prompt hashes remain
pinned to the legacy behavior. New stage strategies are opt-in and report
their configured names so runs can be reproduced.

### LoCoMo second benchmark (2026-10-23)

**Problem**: LongMemEval-S gives every question its own haystack, so Threadline
pays ingestion per question. That does not exercise the product pattern of
building memory once and answering many questions, and it leaves the results
without a second benchmark comparable to Mem0 and Zep.

**Change**: `locomo-semantic-holdout` maps LoCoMo (10 conversations, 1,986 QA)
onto the haystack item shape and reuses the baseline, selector, answer prompts,
judge and pipeline unchanged.
- **Rendering**: speaker names are prefixed (`Ava: …`); both speakers map to
  `user` by default; image turns render their caption as
  `[shared image: …]` (the `query` field is never used); session dates become
  `YYYY/MM/DD (Day) HH:MM`; QUESTION_DATE is the last session date.
- **Amortized ingestion**: each conversation is ingested once into a
  content-addressed cache and every question answers against a read-only copy.
  One-time ingestion cost is attributed per conversation and reported apart
  from per-question answer cost, with amortized cost per question and
  break-even question counts.
- **Scoring**: the primary metric stays the independent gpt-6-astra PASS/FAIL
  judge. LoCoMo's official token F1 is ported exactly (Porter stemmer via
  `nltk`) for paper comparability. The headline excludes the adversarial
  category, as Mem0 and Zep do; adversarial rows are scored against a fixed
  "Not answerable" reference and reported separately with trap hits.
- **Gate**: quick (10 per category, 50 questions) passes if no category loses
  more than 1 case; full (1,986) passes if the headline delta is ≥ −2 points.

**Flags and ablation**: `--locomo-role-map {both-user,a-user-b-assistant}`,
`--locomo-image-render {caption,none}`,
`--locomo-question-date {last-session,none}`, `--locomo-date-format {lme,raw}`,
`--f1-stemmer {porter-nltk,none}`, `--memory-cache {reuse,rebuild}`. Ingest
policy is eager only in v1.

**Compatibility**: `_locomo_prompt_hash` = LME hash plus loader suffixes
(`b9479d4a383ad069` at defaults). The dataset is never committed; its sha256 is
checked by `locomo-dataset-audit`.

**Removal condition**: Not applicable (benchmark). Revisit the rendering
defaults if the role-map or image ablation moves the headline by more than 2
points.

**Protocol fields**: `benchmark`, `dataset_sha256`, loader fields,
`f1_stemmer`, memory-cache fields, `headline_excludes`, `adversarial_gold`.

Sampling note: `--locomo-categories` is sampling filter only; headline already excludes cat 5.

### Version policy v1 (2026-10-23)

**Problem**: Public fact rendering omitted supersession metadata, predecessor
facts could remain active, and cross-predicate restatements could describe one
user slot without being linked.

**Change**: `ThreadlineVersions` deterministically renders linked neighbors and
effective superseded status. The full policy additionally groups compatible
user scalar facts across sessions using subject, entity/qualifier, scalar kind,
and overlapping normalized signatures. It never reads questions or labels and
does not change prompt text.

**Flag and ablation**: `--version-policy {threadline-flat-v1,
threadline-versions-links-v1,threadline-versions-v1}` on holdout commands only;
the links-only value isolates slot grouping.

**Removal condition**: Remove slot grouping if a registered 70-case holdout
shows no knowledge-update gain over flat and any regression elsewhere. A
1–2/10 knowledge-update gain is noise-level and requires fresh-seed validation.

**Protocol fields**: `version_policy`; non-default `versions` row details;
hash and resume key include the selected policy. Defaults remain unchanged.

### M1 session time-window cue (2026-10-23)

**Problem**: Relative-time questions may share no lexical terms with the
relevant episode.

**Change**: `threadline-timewindow-v1` parses relative dates against
QUESTION_DATE and reserves up to half the retrieval/snippet slots for episodes
inside the inferred window. It is deterministic and makes no provider calls.

**Flag and ablation**: `--session-cue {none,threadline-timewindow-v1}`.

**Removal condition**: Remove if the holdout plus fresh-seed check gains no
case and loses any.

**Protocol fields**: session cue, pipeline plan, row `plan.time_window`, and
the non-default prompt hash.

### M2 cue expansion (2026-10-23)

**Problem**: Vocabulary gaps can defeat both episode ranking and fact
prefiltering.

**Change**: `threadline-cueexpand-v1` makes one bounded call for retrieval cues,
then uses absent-from-question terms in BM25 ranking and prefiltering. It is
not an answer call; its tokens are included in selection usage.

**Flag and ablation**: `--cue-expansion {none,threadline-cueexpand-v1}` and
`--cue-weight` in (0, 1], default 0.5.

**Removal condition**: Remove if it does not reach one previously missed gold
session on the holdout or a category loses more than one case.

**Protocol fields**: cue flag/weight and row plan cues, terms, parse status,
and usage.

### M3 bounded verify loop (2026-10-23)

**Problem**: Partial or unsupported selector evidence with explicit missing
terms otherwise proceeds directly to answering.

**Change**: `threadline-verify-v1` performs at most one bounded second retrieval
round from the question plus missing terms and accepts only a strictly better
premise, or an equal premise with new facts. It never reads labels.

**Flag and ablation**: `--retrieval-control
{threadline-oneshot-v1,threadline-verify-v1}`.

**Removal condition**: Remove if abstention accuracy drops below 9/10, it fires
on over half of cases without net gain, or it adds over 25% answer-time cost
without net gain.

**Protocol fields**: retrieval control and row `verify` including firing,
stop reason, sessions, premise, acceptance, and tokens.

### M4 adaptive catalog depth (2026-10-23)

**Problem**: A 200-fact selector catalog can approach the size of a long
conversation and erase answer-time savings.

**Change**: `threadline-adaptive-v1` begins with a 60-fact catalog and escalates
to 200 when the premise is uncertain or no IDs are returned. Small ledgers and
prefilter fallback retain legacy behavior.

**Flag and ablation**: `--catalog-depth
{threadline-fixed200-v1,threadline-adaptive-v1}`; fixed200 remains default.

**Removal condition**: Keep opt-in unless LoCoMo shows reduced recurring cost
without any category losing over one case; remove if escalation exceeds 70%.

**Protocol fields**: catalog depth and row `catalog` tier/sizes.

### --estimate-only honours --seed (2026-10-23)

**Problem**: The LongMemEval estimate path sampled with a hard-coded seed even
when `--seed` was supplied.

**Change**: Estimates report the selected case-id digest, seed, mechanism
flags, and prompt hash; they remain zero-provider-call and disclose omitted
mechanism costs.

**Flag and ablation**: None; correctness fix.

**Removal condition**: Not applicable.

### Latency phase attribution (2026-10-23)

**Problem**: The previous single `latency_ms` hid which stage dominated a case,
and the baseline and memory build ran sequentially even though they are
independent. Session-level concurrency also left long sessions with serial
chunk extraction. Finally, repeated answer-only experiments had to pay the
extraction cost again.

**Change**: Rows now report `latency_breakdown_ms` for `baseline`, `cue`,
`ingest`, `select`, `escalate`, `verify_ingest`, `verify_select`, and `answer`,
plus `baseline_call_ms` and `answer_latency_ms`. The latter is the read-path
sum (`cue + select + escalate + verify_select + answer`) and excludes all
ingestion. Summary p50/p90 are reported for the wall critical path, raw
baseline call, answer latency, and each stage. `latency_ms` remains wall time
until both the baseline and Threadline paths complete; its `baseline` stage is
only the baseline's exclusive contribution to that critical path. The retry
duration remains a separate row diagnostic and is not included in
`answer_latency_ms`.

The baseline request now overlaps runtime memory construction under the same
provider and in-flight limiter. `--threadline-ingest-schedule` selects
`threadline-serial-digest-v1`, `threadline-parallel-v1`, or
`threadline-wave-digest-v1`; if omitted it resolves from `--ingest-workers`
(one worker selects serial digest, more than one selects parallel without
digests). Wave-digest extraction uses a wave-start ledger snapshot plus the
same session's earlier chunk drafts, then persists in source order and links
once per wave. `--threadline-ingest-fanout chunk` distributes extraction calls
per chunk and is valid only with parallel-v1. All database writes remain on
the calling thread and results are persisted in stable session/chunk order.
Verify round-two ingestion follows the same schedule and fan-out.

The optional `--threadline-extract-cache DIR` with
`--threadline-extract-cache-mode {off,record,reuse}` stores content-addressed
extraction drafts and original usage, keyed by model, extraction prompt, and
complete extraction input (including digest). Off is the default and never
touches the directory. Reuse reports cache hits and cached usage separately;
do not interpret replayed usage as newly billed API usage. Cache mode must be
off for every latency or accuracy gate run; it is intended for repeatable,
answer-time-only ablations. The default cache location is not implicit.

These controls are protocol/resume fields, not prompt content: they do not
change `prompt_hash`. Resume requires schedule, fan-out, and cache mode to
match; checkpoints predating these fields resolve schedule from their stored
`ingest_workers`, and default fan-out/cache mode to session/off. The legacy
golden-row comparator omits the additive timing fields alongside `latency_ms`;
all answer, usage, cost, and selection fields remain pinned.

**Flags**: `--threadline-ingest-schedule {threadline-serial-digest-v1,threadline-parallel-v1,threadline-wave-digest-v1}` (default derived from `--ingest-workers`); `--threadline-ingest-fanout {session,chunk}` (default `session`); `--threadline-extract-cache DIR`; `--threadline-extract-cache-mode {off,record,reuse}` (default `off`).

**Ablation**: Compare serial and parallel schedules on identical sampled IDs;
compare session and chunk fan-out under parallel-v1. Wave-digest is a separate
quality/cost variant because its extraction prompt includes digest context.
Use cache record/reuse only for answer-path ablations, never for a latency or
accuracy gate.

**Removal condition**: Remove chunk fan-out if it does not improve median
ingestion latency on a representative sample or changes facts/usages versus
session fan-out. Remove baseline overlap if outputs differ or measured wall
latency does not improve. Remove wave-digest if it regresses the accuracy gate
or costs more than it saves. Remove cache support if replayed facts or usage
cannot be reproduced exactly.

**Protocol fields**: `ingest_schedule`, `ingest_fanout`, `extract_cache_mode`;
row fields `baseline_call_ms`, `answer_latency_ms`, `latency_breakdown_ms`,
`ingestion_cache_hits`, `cached_ingestion_input_tokens`, and
`cached_ingestion_output_tokens`; summary p50/p90 stage latencies and aggregate
cache counters. None changes `prompt_hash`.

**Verification**: Offline fake-provider tests cover critical-path timing,
overlap equivalence, schedule resolution, stable persistence and wave digests,
chunk fan-out equivalence, cache replay, and checkpoint compatibility. No live
model calls are part of this change.

### Recommended 7-case rerun command

Run the same lazy holdout with the new fixes (abstention retry + prompt
calibration + parallel ingestion):

```bash
PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout \\
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \\
  --output reports/7case-rerun-$(date +%Y%m%d-%H%M%S).json \\
  --model gpt-6-luna \\
  --judge-model gpt-6-astra \\
  --retrieval model \\
  --ingest-policy lazy \\
  --cases-per-category 1 \\
  --workers 7 \\
  --ingest-workers 1 \\
  --max-inflight 16 \\
  --answer-prompt v3b \\
  --cap-usd 1.00 \\
  --answer-input-per-million 0.05 \\
  --answer-output-per-million 0.25 \\
  --judge-input-per-million 5.0 \\
  --judge-output-per-million 25.0 \\
  --price-card-date 2026-10-23 \\
  --env-file .env
```

**Note**: Default `--abstain-retry` is on (no flag needed). Use `--seed INT`
(default `20261006`) to pre-register a different stratified sample.

### Ablation command (retry + prompt calibration disabled)

To compare against the new behavior, run with fixes disabled:

```bash
PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout \\
  --dataset benchmarks/longmemeval/longmemeval_s_cleaned.json \\
  --output reports/7case-ablation-$(date +%Y%m%d-%H%M%S).json \\
  --model gpt-6-luna \\
  --judge-model gpt-6-astra \\
  --retrieval model \\
  --ingest-policy lazy \\
  --cases-per-category 1 \\
  --workers 7 \\
  --ingest-workers 1 \\
  --max-inflight 16 \\
  --answer-prompt v3a \\
  --no-abstain-retry \\
  --cap-usd 1.00 \\
  --answer-input-per-million 0.05 \\
  --answer-output-per-million 0.25 \\
  --judge-input-per-million 5.0 \\
  --judge-output-per-million 25.0 \\
  --price-card-date 2026-10-23 \\
  --env-file .env
```

### Why 7-case latency rose

The original serial baseline (~185s/case) scaled linearly: 7 cases * 185s = ~1295s
total. With `--workers 7`, cases ran concurrently, so wall time should have been
~185s + overhead. Instead, wall time was 1190s with per-case latency 470-1180s.

Explanation: **Rate-limit contention**. With 7 concurrent cases each making
ingestion + selection + answer + judge calls, the peak in-flight request count
exceeded provider rate limits, triggering exponential backoff retries (429 Too
Many Requests). The new `retry_count_429` tracking and `--max-inflight K` limiter
will show whether latency came from useful work or retry storms.

### Answer inference and entity gather (2026-10-23)

Problem: selected evidence can support an answer even when the selector marks
the premise incomplete; list/count questions can also lose relevant facts
because the selector chooses too small a subset.

Change: threadline-infer-v1 adds a hash-pinned v3b answer-system policy, with
QUESTION_DATE appended last. threadline-hub-gather-v1 deterministically adds
up to six active ledger facts before version resolution. It uses only question
text and facts; benchmark labels are used only by the separate offline audit.

Flags: --answer-inference {none,threadline-infer-v1} (default none; requires
--answer-prompt v3b and --retrieval model); --entity-gather
{none,threadline-hub-gather-v1} (default none; model retrieval only).

Ablation: keep seed, dataset, prices, and memory identical; compare defaults,
inference only, and inference plus gather. Disable each with its none value.

Removal conditions: remove inference if any LongMemEval abstention flips
PASS-to-FAIL or there is no LoCoMo gain. Remove gather if the offline
evidence-session recall audit shows no gain or the held-out list/count slice
does not improve. Known date-mismatch labels remain deliberately unaddressed.

Protocol: answer_inference and entity_gather are recorded and included in the
compatibility hash. The opt-in row gather contains strategy, shape, keys, topic
terms, candidate IDs, injected IDs, and added IDs. Defaults preserve old hashes
and golden rows.

Pinned LME hashes: all-on + versions 942c08bf48359360; + inference
82c16367e2a7f58b; + inference + gather 117a516cea0311ed; gather-only
37d63e6ecbb7ba7c; defaults + inference 7809a70d7c539b10.
LoCoMo equivalents: 8c77ca8fc48a8103, 8ea4d1540d208f9e,
0406147df70bd6b5, and 1d0b99d8b4c77bf6.

### LoCoMo n=200 sample and ingestion parity (2026-10-23)

Problem: quick-40 was too small to separate repeatable behavior from sample
noise, and LoCoMo lacked the ingestion schedule/fan-out/cache controls used by
LongMemEval.

Change: categories 1-4 use 50 seeded cases each. IDs are pinned by SHA256
e777629e30923ec7f2895e642d132952cfb18cfd78f63cd7cc7b817d157c5382 and
include all quick-40 questions. Optional report-exclude-ids computes a
separate headline only; it never changes sampling. LoCoMo accepts
threadline-ingest-schedule, threadline-ingest-fanout, and extraction-cache
flags. Only wave-digest adds a cache-key discriminator; fan-out/cache mode
must remain output-identical.

The zero-provider-call gather audit on the current 200-case sample fired on
49/200 questions (24.5%), averaging 0.84 gathered facts per question. Tier-1
evidence-session recall was 94.53%; tier-1 plus gather was also 94.53%.
Gather introduced facts outside tier-1 in 19 cases, but did not add an
answer-evidence session. This is retrieval-plumbing evidence only, not an
accuracy win; the live fixed-cache A/B must show whether those facts help
list/count answers.

Ablation: use --cases-per-category 50 --locomo-categories 1,2,3,4
--seed 20261006; reuse one memory cache across all answer arms. Compare
inference/gather arms on the 200 cases and the report-only fresh 160.

Removal condition: do not make a release claim until the fresh-160 gap is
within five points, the full release gate is within two points, and a second
seed confirms the direction. Remove an ingest mode if output-equivalence tests
fail or it regresses the accuracy gate.

Current card for both benchmark command sets: model $0.05 input / $0.25 output
per million tokens; judge $5 input / $25 output per million tokens; card date
2026-10-23. LoCoMo n=200 expected case-ID SHA256:
e777629e30923ec7f2895e642d132952cfb18cfd78f63cd7cc7b817d157c5382.

Latency fix has not passed an accuracy check. Therefore LongMemEval accuracy
runs keep ingest-workers at 1 and omit parallel schedule/fan-out flags. LoCoMo
may build its shared cache with four workers, then reuse it unchanged across
answer arms. Example configurations:

    LC="--dataset benchmarks/locomo/locomo10.json --model gpt-6-luna --judge-model gpt-6-astra --retrieval model --ingest-policy eager --session-ranker bm25-v1 --preference-trigger v2 --baseline-question-date on --abstain-detector v1 --answer-selector-hints show --answer-prompt v3b --session-cue threadline-timewindow-v1 --cue-expansion threadline-cueexpand-v1 --cue-weight 0.5 --retrieval-control threadline-verify-v1 --catalog-depth threadline-adaptive-v1 --version-policy threadline-versions-v1 --locomo-role-map both-user --locomo-image-render caption --locomo-question-date last-session --locomo-date-format lme --f1-stemmer porter-nltk --memory-cache-dir reports/locomo-memory-cache --memory-cache reuse --cases-per-category 50 --locomo-categories 1,2,3,4 --seed 20261006 --workers 7 --ingest-workers 4 --max-inflight 16 --answer-input-per-million 0.05 --answer-output-per-million 0.25 --judge-input-per-million 5 --judge-output-per-million 25 --price-card-date 2026-10-23 --cap-usd 4 --store-context --env-file .env"
    PYTHONPATH=src python3 -m threadline.cli locomo-semantic-holdout $LC --output reports/locomo200-L0.json
    PYTHONPATH=src python3 -m threadline.cli locomo-semantic-holdout $LC --answer-inference threadline-infer-v1 --output reports/locomo200-L1.json
    PYTHONPATH=src python3 -m threadline.cli locomo-semantic-holdout $LC --answer-inference threadline-infer-v1 --entity-gather threadline-hub-gather-v1 --output reports/locomo200-L2.json

For LongMemEval, estimate each arm first. Keep one-worker ingestion until the
latency change clears its accuracy gate:

    LM="--dataset benchmarks/longmemeval/longmemeval_s_cleaned.json --model gpt-6-luna --judge-model gpt-6-astra --retrieval model --ingest-policy lazy --session-ranker bm25-v1 --preference-trigger v2 --baseline-question-date on --abstain-detector v1 --answer-selector-hints show --answer-prompt v3b --session-cue threadline-timewindow-v1 --cue-expansion threadline-cueexpand-v1 --cue-weight 0.5 --retrieval-control threadline-verify-v1 --catalog-depth threadline-adaptive-v1 --version-policy threadline-versions-v1 --ingest-workers 1 --cases-per-category 10 --seed 20261006 --workers 10 --max-inflight 32 --answer-input-per-million 0.05 --answer-output-per-million 0.25 --judge-input-per-million 5 --judge-output-per-million 25 --price-card-date 2026-10-23 --cap-usd 5 --store-context --env-file .env"
    PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout $LM --estimate-only --output reports/holdout70-estimate.json
    PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout $LM --output reports/holdout70-R0.json
    PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout $LM --answer-inference threadline-infer-v1 --output reports/holdout70-R1.json
    PYTHONPATH=src python3 -m threadline.cli longmemeval-semantic-holdout $LM --answer-inference threadline-infer-v1 --entity-gather threadline-hub-gather-v1 --output reports/holdout70-R2.json

Run the gather audit without a provider call, using the same memory cache:

    PYTHONPATH=src python3 -m threadline.cli threadline-gather-audit --benchmark locomo --dataset benchmarks/locomo/locomo10.json --memory-cache-dir reports/locomo-memory-cache --model gpt-6-luna --cases-per-category 50 --locomo-categories 1,2,3,4 --seed 20261006 --ingest-workers 4 --output reports/locomo-gather-audit-200.json

For the fresh-160 headline, pass the saved quick-40 report JSON to
--report-exclude-ids. It reads case IDs from report rows, computes only a
secondary metric, and rejects IDs outside the selected 200-case sample.
