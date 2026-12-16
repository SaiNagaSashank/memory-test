# NovaCart — agent-memory evaluation dataset

Synthetic, fictional e-commerce project for comparing Cognee, Mem0 and Graphiti (open source) through OpenCode, with an optional no-memory control. SeaweedFS is the shared raw-object store; each provider retains its own supported internal storage. No real credentials, customer data or production integrations are included.

## Contents
- `memory_sources/`: 71 Markdown records (6 architecture, 20 conversations, 10 ADRs, 10 bug reports, 10 requirement updates, 15 distractors).
- `agent_workspace/`: 6 Python starter modules containing 10 deliberately unfinished functions. These are isolated exercises, not running microservices.
- `evaluation_private/cases/`: 50 individual JSON evaluation cases (S1–S6: 10/10/10/5/10/5).
- `evaluation_private/reference_implementations.json`: reference solutions, strictly private.
- `evaluation_private/check.py`: executable coding checks and exact-answer / evidence / relation scoring helpers; no external Python dependencies.
- `source_manifest.json`: stable source IDs, timestamps, paths and hashes.
- `validation_report.json`: packaging checks and local reference-test results.

## Isolation and ingestion protocol
1. Upload only `memory_sources/` to the benchmark input bucket (or a provider-specific input prefix). Do not upload the entire ZIP into a memory ingestion pipeline. Keep evaluation files, reference solutions, manifest if it includes irrelevant records, and test outputs inaccessible to the agent. The evaluator may keep a separate protected object prefix for results.
2. Each source has a stable manifest ID. Preserve it as metadata and record mappings from provider chunks, graph facts or memory items back to source IDs. If metadata is unsupported, prefix the source text with its ID before ingestion and record the limitation; do not give a provider additional semantic hints.
3. Ingest in manifest order using original timestamps when the provider supports them. The architecture is the initial policy snapshot. Effective dates in updates supersede only their named field. Conversation files represent separate historical sessions; ingest them through a common adapter, with the same content for each system. Use two independently isolated provider namespaces: clean (56 records excluding distractors) and noisy (all 71). S1 uses clean; S3 uses noisy; S2/S4/S5/S6 use clean. Reusing S1 facts in S3 is deliberate: it measures retrieval under noise. Do not ingest agent answers or evaluation prompts.
4. Run each case in a new OpenCode session, with the same model, system prompt, token budget, memory tool exposure and retrieval budget (proposed top-k=5 returned items), where supported. Record differences in provider defaults. Use a fresh copy of `agent_workspace/` for every coding case. For question cases use an empty workspace. Disable access to old sessions, repository instructions containing answers, raw source files, external search and other memory systems. Do not let agent tools access the evaluator directory. No-memory control receives no external memory; report its retrieval/ingestion and native graph metrics as N/A.
5. For S1/S3/S5 ask the agent to return a short answer only; for S2 require JSON with `answer` and `relationships` (subject/predicate/object triples). This is an output format instruction common to all systems, not an answer hint. Capture actual retrieval results separately, before generation, with source mapping where possible. Use the private ground truth only after the run. S4/S6 prompts ask for an edit; execute the private tests against the edited copy in an isolated process with a timeout and no network.
6. To compare freshness, all updates remain ingested for every temporal question; historic questions require the policy effective at the requested date. Do not filter later facts out of search on behalf of one provider. Record unsupported capabilities as N/A rather than inventing values.
7. Keep raw prompts, retrieval results, model usage, timings, code diffs, test outputs and provider versions as separate per-run artifacts. Do not make these artifacts available to the agent. Repeat runs if budget permits; disclose sample size and run-to-run variability.

## Ten metrics (definitions)
| Metric | Calculation |
|---|---|
| Recall accuracy | S1 exact normalized answer passes / 10. |
| Retrieval precision | S3 mean per-query relevant returned items / returned items, using source mapping and content relevance; empty retrieval = 0; unmappable results = unavailable, report coverage. |
| Multi-hop accuracy | S2 answer passes / 10. Report path support separately using the same triples; correctness alone does not prove graph traversal. |
| Relationship accuracy | S2 micro precision of returned canonical triples against expected triples; normalize predicates via a declared common mapping. Report returned triple count and expected-triple coverage to expose omissions. This is answer-level relationship accuracy; native graph extraction is optional and must be labeled separately. |
| Task success | S6 cases passing every vector / 5. |
| Repeated mistake rate | S4 cases exhibiting the specified historical failure / cases with a valid executable implementation and conclusive targeted probe. The first vector in each S4 case is the targeted incident probe. Report non-executable/inconclusive cases separately; also report full regression pass counts. |
| Memory freshness | S5 correct current/historical numeric responses / 10; separately report 6 current and 4 historical probes. |
| Ingestion latency | Wall-clock submission through searchable readiness; report total per corpus and per-source where observable. Include async build/index completion. |
| Retrieval latency | P50/P95 of wall-clock memory tool calls, excluding answer generation; include errors separately; report sample count. |
| Token consumption | Actual input/output tokens per task including provider-side LLM calls when observable; report ingestion tokens separately and amortize transparently if desired. Missing provider usage must be flagged, not treated as zero. |

The check script implements scoring primitives and executable checks, not provider adapters, OpenCode orchestration, latency/token instrumentation, Streamlit, or benchmark results. Those are later POC steps. Source-level relevance is a starting judgment: if a provider distills several facts into one item, audit whether that item actually supports the prompt; do not count a source ID alone as proof. Use a frozen normalization mapping and identical scoring rules across providers. With 50 cases, results are exploratory, not a market-wide ranking. Some ADRs intentionally repeat architecture facts, and some questions may be answerable via a single useful retrieved fragment; measure evidence coverage rather than assuming every correct answer required graph traversal.

## Local checks
From the extracted dataset root (Python 3.10+):
```
python evaluation_private/check.py --self-test
python evaluation_private/check.py --workspace agent_workspace --case S4-01
```
The first command checks reference implementations against all coding vectors. The second intentionally fails on an unmodified starter module; pass a separately edited workspace for a real agent result. Execute agent-written Python only inside a sandbox; the checker itself is not a sandbox.
