# Agent Memory Evaluation

This project prepares Cognee OSS, Mem0 OSS and Graphiti OSS with OpenCode, AWS Bedrock,
Qdrant, Neo4j Community and SeaweedFS. Cognee's full 71-document NovaCart run is
persisted and can be reopened for retrieval and graph inspection. The evaluation dataset
is in `datasets/`. Never ingest private evaluation ground truth.

## Prerequisites and Python

Use Windows x64, Python 3.11, Docker Desktop with Linux containers and Compose,
Node.js/npm, Git and AWS CLI. Python 3.11 satisfies the published framework Python
requirements. A project-local Python 3.11.9 runtime was installed in `.tools/python311`
because the registered Python 3.12 path was missing. No global Python packages are used.
The Windows Store Python alias is not a working interpreter.

```powershell
# On another machine with working Python 3.11:
py -3.11 -m venv .venv
# On this machine, if recreating the virtual environment:
.\.tools\python311\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Optional activation: `.\.venv\Scripts\Activate.ps1` in PowerShell, or
`.venv\Scripts\activate.bat` in cmd. If execution policy blocks activation, use
the explicit interpreter paths above; no system policy changes are needed.
`requirements.in` records direct requirements. `requirements.txt` is the resolved
environment freeze when installation succeeds. Do not treat an unresolved input
file as an installed lock. To resolve again deliberately, install `requirements.in`,
run `pip check`, then freeze the environment into `requirements.txt`.

## Environment

The existing `.env` is not Compose-compatible (invalid key syntax on line 3) and
has been preserved. This setup uses an ignored `.env.setup` copied from `.env.example`
with generated local service credentials. On another machine, copy `.env.example`
to `.env.setup` and set strong, distinct local
Neo4j passwords and S3 credentials; example placeholders are not usable credentials.
The verification script loads `.env` and then `.env.setup`, without overriding shell variables.
Bedrock uses `AWS_BEARER_TOKEN_BEDROCK` for Nemotron in `AWS_REGION` (us-east-1).
Cognee Titan embeddings use the independent `BEDROCK_EMBEDDING_API_KEY` and
`BEDROCK_EMBEDDING_REGION` (ap-south-1); do not copy one credential into the other
setting. Cognee's LiteLLM calls carry the selected key per engine, and Titan requests
carry an explicit regional routing option so they cannot inherit the LLM region.
No AWS credentials are generated or permissions changed by this project.
Keep `.env`, `.env.setup`, `.tools`, and `infrastructure/s3.json` out of Git.

The fixed model IDs are `nvidia.nemotron-super-3-120b` and
`amazon.titan-embed-text-v2:0`. Titan is explicitly requested at 1024 dimensions.
Model access and availability depend on your AWS account and region; failures must
be resolved using your existing approved access process without silently substituting models.

## Infrastructure

Start Docker Desktop in Linux-container mode first. Existing unrelated containers
occupy ports 6333, 6334 and 8333, so this project uses 16333, 16334 and 18333.
Check those ports plus 7474, 7687, 7475 and 7688 are free. For example:

```powershell
Get-NetTCPConnection -State Listen | Where-Object LocalPort -in 16333,16334,7474,7687,7475,7688,18333
if (-not (Test-Path infrastructure/s3.json)) { .\.venv\Scripts\python.exe scripts/configure_s3.py }
docker compose --env-file .env.setup config --quiet
docker compose --env-file .env.setup up -d --wait --wait-timeout 600
docker compose --env-file .env.setup ps
# Stop while retaining named volumes:
docker compose --env-file .env.setup down
```

Do not use `down -v`; it removes persisted data. The S3 configuration writer refuses
to overwrite an existing credential file. Coordinate credential rotation manually.
Container image versions are pinned in Compose. The SeaweedFS `server` command runs
master, volume, filer and S3 components together; filer metadata and volume data are
persisted under `/data`. Internal component ports are not published. All services
share the dedicated Compose `memory` network and restart unless stopped.
Each Neo4j container has a 1536 MB limit, a 512 MB maximum heap and a 256 MB
page cache for this small development setup. Container health uses lightweight HTTP
readiness; the verifier separately checks authenticated Bolt read queries. Allow
several minutes for first startup on a resource-constrained Docker Desktop VM.

| Service | Host endpoint |
|---|---|
| Qdrant REST / dashboard | http://127.0.0.1:16333 / http://127.0.0.1:16333/dashboard |
| Qdrant gRPC | 127.0.0.1:16334 |
| Cognee Neo4j Browser / Bolt | http://127.0.0.1:7474 / bolt://127.0.0.1:7687 |
| Cognee full-run Neo4j Browser / Bolt | http://127.0.0.1:7476 / bolt://127.0.0.1:7689 |
| Graphiti Neo4j Browser / Bolt | http://127.0.0.1:7475 / bolt://127.0.0.1:7688 |
| SeaweedFS S3 | http://127.0.0.1:18333 |
| SQLite | `results/evaluation.sqlite3` |

## OpenCode

The CLI is installed locally, avoiding a global npm installation:

```powershell
npm.cmd install --prefix .tools/opencode @opencode/cli@2.5.1 --cache .cache/npm
.\.tools\opencode\node_modules\.bin\opencode.cmd --version
```

Use `npm.cmd` when PowerShell blocks `npm.ps1`. OpenCode documents Amazon Bedrock
support; no memory plugins or harness integrations are configured in this phase.
The local CLI path is recognized by the verification script.

## SeaweedFS object storage

`src/storage` provides a synchronous Boto3 client for the local SeaweedFS S3 gateway
and an artifact manager that returns source documents in the common provider format.
The client uses path-style requests and explicit local credentials. Set
`S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY` as shown in
`.env.example`. The loader takes shell values first, followed by `.env` and
`.env.setup`. The endpoint must be loopback HTTP(S). The default signing region is
`us-east-1` and can be set with `S3_REGION`.

| Bucket | Object keys |
|---|---|
| `novacart-sources` | `<category>/<filename>.md` for architecture, conversations, decisions, bugs, updates, and distractors |
| `evaluation-artifacts` | `<provider>/<run_id>/<name>` for cognee, mem0, graphiti, and baseline |

The uploader validates the expected categories, the exact `memory_sources/` inventory,
and all local hashes against `source_manifest.json` before writing. The source bucket
stores the original bytes and records document IDs, categories, timestamps, and relative
paths in object metadata. A repeat upload skips an object only after checking its metadata
and hashing its stored bytes. Verification also fails on unexpected source-bucket keys.
The upload scope is limited to the approved manifest. Keep `agent_workspace/` and
`evaluation_private/` separate from this corpus.

```powershell
.\.venv\Scripts\python.exe scripts/upload_dataset.py --dataset-path datasets
.\.venv\Scripts\python.exe scripts/upload_dataset.py --dataset-path datasets --verify-only
.\.venv\Scripts\python.exe scripts/upload_dataset.py --dataset-path datasets
```

Verification-only mode reads existing objects and reports matching objects as unchanged.
Both modes exit nonzero on validation or verification failures.

```powershell
$storageTestTmp = Join-Path '.cache' ('pytest-storage-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $storageTestTmp tests/test_seaweedfs_storage.py tests/test_provider_interface.py
$env:RUN_SEAWEEDFS_INTEGRATION = '1'
$storageTestTmp = Join-Path '.cache' ('pytest-storage-live-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $storageTestTmp tests/test_seaweedfs_integration.py
```

The live tests create and clean up uniquely named buckets. The client uses single-request
uploads for the corpus and small artifacts. It computes integrity from streamed SHA-256
reads and does not interpret ETags as content hashes. Optional SDK checksum headers are
disabled through `when_required` for S3 compatibility. SeaweedFS 4.57 passed the
path-style operations used here, including paginated listing and custom metadata.

## Cognee compatibility

Cognee 1.6.14 uses its built-in LanceDB adapter at the pinned LanceDB 0.39.0
version. Each compatibility run uses a unique temporary root containing its
own `.cache/cognee-vectors` LanceDB store, SQLite database, and local files.
The verifier confirms the adapter class and resolved path, inserts vectors
through the full Cognee pipeline, checks their 1024-dimensional stored rows,
retrieves them through both the vector adapter and Cognee's `CHUNKS` search,
and verifies source-scoped entities and relationships in the dedicated Neo4j
instance. It then deletes only its uniquely named Cognee dataset and checks
that its graph and vector rows are gone. Temporary local files are removed at
exit. The report is written to `results/cognee-compatibility.json`.

```powershell
docker compose --env-file .env.setup up -d --no-deps --wait --wait-timeout 600 neo4j-cognee
.\.venv\Scripts\python.exe scripts/verify_cognee.py
```

Settings are in `configs/cognee.yaml`. Set `AWS_REGION` and
`AWS_BEARER_TOKEN_BEDROCK` for Nemotron, and `BEDROCK_EMBEDDING_REGION` and
`BEDROCK_EMBEDDING_API_KEY` for Titan, through the existing environment. The
probe also reads `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD` from that environment. The
dedicated Cognee Bolt listener is on host port 7687. The pinned Neo4j image
includes APOC Core and the Cognee service enables the three entries used by
its native graph write methods. LanceDB stores its files locally; it does not
need a service container. The configured persistent store is
`.cache/cognee-vectors`, overridable through `COGNEE_VECTOR_STORAGE_PATH`.
The verifier passes a unique temporary path for each run. Qdrant remains
configured for Mem0.

Cognee caches settings and engines within a process. Apply settings before
importing Cognee and use a fresh process for a different run configuration.
The compatibility probe uses one unique dataset on the dedicated graph and
removes only graph records carrying that dataset's source reference. Neo4j
Community cannot create a database per dataset, so backend access control is
disabled in this single-user probe. It does not start per-dataset Neo4j
containers. The native LiteLLM configuration receives each model's key through
its own engine. Nemotron routes to us-east-1; Titan routes to ap-south-1 and
requests 1024-dimensional vectors. The Titan routing adapter enforces one
in-flight embedding request and records request latency and throttling observations.

```powershell
$compatTestTmp = Join-Path '.cache' ('pytest-cognee-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $compatTestTmp tests/test_bedrock_client.py tests/test_cognee_config.py tests/test_cognee_compatibility.py tests/test_provider_interface.py tests/test_seaweedfs_storage.py
```

## Cognee retrieval and graph inspection

Step 4.3.3 reopens the completed run `cognee-full-20261217-f3bfc712` from its
run-specific SQLite and LanceDB directories and the dedicated Neo4j instance at
`bolt://127.0.0.1:7689`. Reopening checks the final ingestion report, model and
region settings, source manifest, completed Cognee pipeline runs, chunk vectors,
and 71 graph document nodes before importing Cognee. It rejects the pilot graph
and incomplete runs. Searches and inspections never call `add()` or `cognify()`.

```powershell
.\.venv\Scripts\python.exe scripts/search_cognee.py --list-strategies
.\.venv\Scripts\python.exe scripts/search_cognee.py --run-id cognee-full-20261217-f3bfc712 --query "What happens when a payment fails?" --top-k 5
.\.venv\Scripts\python.exe scripts/search_cognee.py --run-id cognee-full-20261217-f3bfc712 --query "How does Order Service use Inventory Service?" --strategy graph_context --top-k 3 --json-output results/graph-context.json
.\.venv\Scripts\python.exe scripts/inspect_cognee.py --run-id cognee-full-20261217-f3bfc712 --summary
.\.venv\Scripts\python.exe scripts/inspect_cognee.py --run-id cognee-full-20261217-f3bfc712 --export-json results/cognee-knowledge-graph.json
```

Search arguments: `--run-id`, `--query`, `--top-k`, `--strategy`,
`--json-output PATH`, `--persist-artifact`, and `--list-strategies`.
The graph CLI accepts `--summary`, `--export-json PATH`, `--persist-artifact`,
`--entity-type`, `--relationship-type`, `--entity-name`, `--max-nodes`, and
`--max-edges`. SeaweedFS artifact persistence is optional and verifies a readback.
Graph exports retain the complete graph summary while labeling displayed node
and edge counts after filtering. Edges with endpoints outside the displayed
node set are omitted.

The primary comparative retrieval mode is **`chunks`**, Cognee's native
`CHUNKS` vector search. It returns ranked, inspectable source passages to the
common provider response; the common agent performs any final reasoning.
`chunks_lexical` uses native BM25 ranking, but Cognee's public result omits its
numeric score in this configuration. `summaries` returns stored summaries.
`graph_context` uses `GRAPH_COMPLETION` with `only_context=True` to return
native graph edges and evidence without a final LLM answer. `graph_answer`
exposes Cognee's generated answer only in response metadata for feature
demonstrations. Native graph-answer search may persist Cognee session QA
metadata: one demonstration created one `SessionQAVector_text` row. The 359
original corpus vectors and 71 source documents remain intact. Do not use
the answer mode for the primary comparison. Cognee 1.6.14 also has native `TEMPORAL` search; this adapter
does not expose it because the time anchoring of the 71 source headers has not
been verified against its native `Timestamp` ranking. Raw Cypher is not enabled.

The `top_k` value is passed to native Cognee search and capped at 20. The
application passes at most 12,000 characters of retrieved context; it reports
native result count and any application truncation separately. Native vector
distance is preserved when present (lower is better). Missing scores, source
references and token usage remain unknown rather than being fabricated.
Retrieval latency starts immediately before search and excludes provider
initialization, which is reported separately. Request counts, available token
usage, pacing, retries, source IDs and errors are recorded per search. The
configured Bedrock models, regions, dataset, and run scope remain fixed for
later framework comparisons. No formal benchmark score is calculated here.

Inspection reads only nodes and relationships carrying this run's dataset ID.
It distinguishes entity-to-entity semantic links from structural/provenance
links and entity-to-timestamp annotations. Reset remains unsupported because
safe scoped deletion on the shared Neo4j Community backend cannot be guaranteed.

```powershell
$env:RUN_COGNEE_INTEGRATION='1'
$step433Tmp = Join-Path '.cache' ('pytest-step433-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $step433Tmp tests/test_cognee_retrieval.py tests/test_cognee_inspection.py
```

## Mem0 ingestion

Step 4.4.2 uses Mem0 OSS 2.2.1 with the configured Nemotron and Titan Bedrock
regions and independent bearer credentials. `Mem0Provider` implements the common
asynchronous provider interface for ingestion. It submits one complete,
manifest-verified SeaweedFS source per native `Memory.add(..., infer=True)` call,
in the same timestamp and source ID order as the completed Cognee run. All
documents in a run share `novacart-project` as their Mem0 user scope. Each run
has a separate Qdrant collection and SQLite history database. No source
document is assigned its own user namespace.

```powershell
.\.venv\Scripts\python.exe scripts/ingest_mem0.py --pilot --run-id mem0-pilot-20261217-<unique-hex>
.\.venv\Scripts\python.exe scripts/ingest_mem0.py --pilot --run-id mem0-pilot-20261217-<unique-hex> --verify-only
.\.venv\Scripts\python.exe scripts/ingest_mem0.py --full --run-id mem0-full-20261217-<unique-hex>
.\.venv\Scripts\python.exe scripts/ingest_mem0.py --full --run-id mem0-full-20261217-<unique-hex> --verify-only
# Only after an audited partial run with a failed, unwritten source:
.\.venv\Scripts\python.exe scripts/ingest_mem0.py --full --run-id mem0-full-20261217-<same-hex> --resume
```

The pilot must pass before starting a full run. Ingestion writes a checkpoint
after each source to `results/mem0-<run-id>.json` and uploads the final or
failed report to SeaweedFS `evaluation-artifacts/mem0/<run-id>/`. Verification
opens the existing run in a new process, checks the 1024-dimensional Qdrant
vectors, their scope and source metadata, and native Mem0 search. It writes
`results/mem0-verification-<run-id>.json`. Completed runs are retained.
Duplicate ingestion into an existing run is refused; partial runs are
preserved and are not automatically restarted. Resume checks the original
checkpoint against Qdrant and Mem0 history, confirms that the failed source
left no vector or saved message, then processes only the remaining documents.
The original partial report is retained separately from the recovery report.
Both Bedrock credentials are tested with minimal model calls before submitting
sources; preflight usage is reported separately from document processing.

The report records document submission and processing separately from retained
memory contribution. Native ADD, UPDATE and DELETE events are counted when
Mem0 returns them. Source provenance is assigned only when an event's memory
ID and stored metadata confirm the source. Mem0 may produce no retained memory
for a processed document; the report records this without inventing a source
link. Mem0's native graph capability is not assumed.

The verified pilot is `mem0-pilot-20261217-fb025fb2`: 6/6 processed,
30 retained memories and 30 vectors. The verified full run is
`mem0-full-20261217-1a9496a8`: 71/71 processed, 93 retained memories and
93 vectors, with 61 sources contributing retained memories. Ten distractor
documents were processed without a retained memory. The full run was safely
resumed after an invalid LLM JSON envelope at `CONV-13`; the original partial
report and failed recovery attempt are preserved under `results/`. The
completed Mem0 collection and SQLite history remain available. In this pinned
Mem0 build, native add returned 93 ADD events and no UPDATE or DELETE events
for the full run. That is an observed native behavior, not an application
conflict-resolution rule. Optional spaCy models were unavailable; native
vector search and persistence verification passed.

## Mem0 retrieval and inspection

Step 4.4.3 reopens only completed Mem0 reports. The full run uses the recovered
report `results/mem0-recovery-mem0-full-20261217-1a9496a8.json`; its earlier
partial checkpoint is rejected. Search calls the pinned Mem0 2.2.1 native
`Memory.search` API with the shared `novacart-project` user filter and the
configured top-k limit (default 5, maximum 20). Results retain native IDs,
scores, order, source references confirmed by the ingestion report and stored
metadata, and available creation timestamps. Retrieval returns evidence only.
It records cold initialization separately from each search, plus request,
latency, retry, pacing, and available token measurements. Unknown token and
throttle counts remain null.

```powershell
.\.venv\Scripts\python.exe scripts\search_mem0.py --run-id mem0-full-20261217-1a9496a8 --query "What happens when a payment fails?" --top-k 5 --json-output results\mem0-search-payment-20261217.json
.\.venv\Scripts\python.exe scripts\search_mem0.py --run-id mem0-full-20261217-1a9496a8 --smoke --top-k 5
.\.venv\Scripts\python.exe scripts\inspect_mem0.py --run-id mem0-full-20261217-1a9496a8 --summary --export-json results\mem0-inspection-full-20261217.json
$env:RUN_MEM0_INTEGRATION='1'
.\.venv\Scripts\python.exe -m pytest -q tests\test_mem0_retrieval.py tests\test_mem0_inspection.py
```

The JSON exports contain search metrics and evidence or all retained memory
records, source provenance, and SQLite history events. `--persist-artifact`
also stores a read-back-verified copy in the existing SeaweedFS artifact
bucket. Inspection scrolls persisted Qdrant payloads and opens SQLite history
read-only; it makes no model calls. The completed full run has 93 retained
memories/vectors, 1024 dimensions, 61 contributing sources out of 71 processed
documents, and 93 ADD, zero UPDATE, zero DELETE history events. Graph inspection
is N/A. Scoped reset is unsupported for retained evaluation collections.

In the five public-source smoke queries, native search returned the
`maple-replay` queue (`CONV-04`), the Order/Inventory/Redis dependency
(`ADR-03`), the permanent decline fix (`BUG-02`), and the April 8 reservation
expiry change (`UPD-08`). For the separate Maple Stationery distractor query,
the top five returned NovaCart memories and no retained Maple Stationery
memory. For reservation expiry, the original 15-minute rule (`ARCH-04`), April
2 change to 20 minutes (`UPD-02`), and April 8 change to 25 minutes (`UPD-08`)
coexist as separate memories; the April 8 query ranked the latest change first.
This is an observation of retrieval, not automatic conflict resolution or a
formal evaluation score. Native keyword enhancement reported missing optional
spaCy models, while semantic retrieval completed.

The refreshed five-query run initialized in 4.251 seconds. Warm retrievals
took 2.147, 0.389, 2.047, 1.941, and 2.018 seconds, respectively. Each made
one embedding request and zero LLM requests. Reported embedding input tokens
were 9, 14, 12, 13, and 13; no retries were observed, and throttle counts were
unavailable. The first
standalone payment-failure search returned `BUG-07`, `CONV-12`, `ARCH-03`,
`ARCH-02`, and `ARCH-04` with 2.285 seconds retrieval latency. The inspection
export was also read back from SeaweedFS successfully.

## Graphiti compatibility probe

Step 4.5.1 configures graphiti-core 0.32.1 on the dedicated Graphiti Neo4j
endpoint (`bolt://127.0.0.1:7688`). The LLM and embedding adapters use the
existing Boto3 bearer-session Bedrock client with independent credentials,
Nemotron in `us-east-1`, Titan V2 in `ap-south-1`, 1024 dimensions, bounded
retries, sequential requests, and pacing. Every Graphiti model slot is passed
explicitly. The cross-encoder slot rejects calls because this probe uses
Graphiti's native edge hybrid RRF retrieval, which needs no extra model.

```powershell
.\.venv\Scripts\python.exe scripts\verify_graphiti.py
.\.venv\Scripts\python.exe scripts\verify_graphiti.py --schema-audit
$env:RUN_GRAPHITI_INTEGRATION='1'
$step451Temp = Join-Path '.cache' ('pytest-step451-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $step451Temp tests\test_graphiti_config.py tests\test_graphiti_compatibility.py
```

The successful synthetic probe is recorded in
`results/graphiti-compatibility-graphiti-probe-2846074280d6.json`. It ingested
three Atlas Checkout episodes dated January 1, February 1, and March 1, 2026
into a unique temporary group. Graphiti persisted 3 episodes, 3 entities, 3
relationships, and 6 stored 1024-dimensional vectors. A separate Python
process reopened the graph and retrieved facts; the verifier then removed all
6 probe nodes by exact group ID. It never ingested NovaCart documents.

The probe observed the 15-minute Redis fact valid from January 1 until
February 1, the 30-minute fact valid from February 1 until March 1, and the
PostgreSQL replacement fact valid from March 1. Two old relationships had
`invalid_at` and `expired_at` timestamps. Native RRF retrieval still returned
historical invalidated facts for a current-state query, so callers must inspect
temporal properties before treating a result as current. A separate historical
query returned the old facts. The three ingestion durations were 74.612,
51.434, and 24.483 seconds; main-process retrieval took 1.385 and 2.130
seconds. The main process recorded 12 LLM and 23 embedding requests, 17,161
LLM input tokens, 765 LLM output tokens, and 179 embedding input tokens. One
SDK retry and two recovered schema-validation failures occurred. Throttle
counts and retry wait time were unavailable. Initialization was measured
separately in the report.

The read-only schema audit at `results/graphiti-schema-audit.json` found 27
range, 4 full-text, and 2 lookup indexes, with no constraints or vector
indexes. This pinned Graphiti build stores vectors as Neo4j properties and
searches them with `vector.similarity.cosine`; the probe verified 1024-value
properties and native search. The dedicated database had zero nodes after
scoped cleanup. The adapter creates no OpenAI clients and makes no additional
reranking model requests.

## Graphiti ingestion

Step 4.5.2 adds `GraphitiProvider` and `scripts/ingest_graphiti.py`. The adapter
uses native `Graphiti.add_episode` once per complete, manifest-verified
SeaweedFS source, in the same timestamp and source-ID order as the completed
Cognee and Mem0 runs. The episode name is the stable source ID; the native
episode UUID, source URI, category, SHA-256, and original reference timestamp
are recorded in the run report. Graphiti 0.32.1 treats the `uuid` argument to
`add_episode` as an *existing* episode ID, so new episodes are created without
it. Before each add, the adapter checks for the source name in the exact run
group and refuses a duplicate. Each episode is checkpointed locally. Partial
runs are preserved and are not automatically resumed because Graphiti can
partially commit graph writes before a failed call returns.

```powershell
.\.venv\Scripts\python.exe scripts\ingest_graphiti.py --pilot --run-id graphiti-pilot-20261217-<unique-hex>
.\.venv\Scripts\python.exe scripts\ingest_graphiti.py --pilot --run-id graphiti-pilot-20261217-<same-hex> --verify-only
.\.venv\Scripts\python.exe scripts\ingest_graphiti.py --full --run-id graphiti-full-20261217-<unique-hex>
.\.venv\Scripts\python.exe scripts\ingest_graphiti.py --full --run-id graphiti-full-20261217-<same-hex> --verify-only
```

The completed pilot is `graphiti-pilot-20261217-4b8cf4e7`: 6/6 episodes,
23 semantic entities, 29 semantic relationships, 54 structural `MENTIONS`
relationships, and 52 stored 1024-dimensional vectors. The completed full
run is `graphiti-full-20261217-a709d53e`: 71/71 episodes, 109 semantic
entities, 107 semantic relationships, 251 structural `MENTIONS`
relationships, and 216 stored 1024-dimensional vectors. The full graph has
107 relationships with validity times, 4 with native `invalid_at`, and 4 with
`expired_at`. Both runs were reopened in separate Python processes. The
verifier compared all persisted episode content hashes, source URIs, and
original timestamps; it found zero cross-group relationships. Native RRF
retrieval returned five scoped facts for each of six public category queries.

The pilot used 4.492 seconds for initialization, 0.282 seconds to retrieve
sources from SeaweedFS, and 472.617 seconds for episode processing; the
end-to-end ingestion boundary was 481.643 seconds. The full run used 1.937,
1.645, 1993.655, and 2001.308 seconds for those respective boundaries.
Ingestion-only metrics exclude credential preflight and verification search.
The pilot recorded 70 LLM requests, 111,239 LLM input tokens, 6,959 LLM
output tokens, 170 embedding requests, and 1,033 embedding input tokens.
The full run recorded 431 LLM requests, 823,360 LLM input tokens, 29,988 LLM
output tokens, 724 embedding requests, and 4,708 embedding input tokens.
There were no SDK retries; Graphiti's structured response validator recovered
24 pilot and 113 full-run malformed outputs within its bounded retry. Throttle
counts and retry wait times were unavailable. Each per-episode duration ends
after persisted episode confirmation. Exact per-source native-search latency
was not measured; batch search succeeded after processing and in new processes.

Graphiti created and invalidated temporal relationships natively. Some
invalidated facts are broad or surprising, so the report records their
timestamps and episode IDs without treating invalidation as ground truth.
The full graph and pilot graph remain available for the next phase. A failed
earlier pilot attempt, `graphiti-pilot-20261217-7d52c36f`, is retained as
diagnostic evidence; it processed zero sources after the SDK rejected a new
UUID passed to `add_episode`. No global graph reset was performed. Retrieval
and complete graph inspection on the common provider interface remain for
Step 4.5.3.

## Evaluation comparison

The evaluation compares complete memory framework configurations. Cognee uses
LanceDB with Neo4j, Mem0 uses Qdrant, and Graphiti uses Neo4j for graph and
vector storage. Database differences will be disclosed when interpreting
accuracy and performance metrics. All other controllable evaluation
conditions will remain identical.

## Verification

```powershell
.\.venv\Scripts\python.exe scripts/verify_setup.py
```

The verifier checks the project virtual environment, each required import, `pip check`,
all four healthy containers, Qdrant REST, both Neo4j read queries, S3 bucket/object
roundtrip and cleanup, SQLite, OpenCode, AWS identity, one minimal LLM call and one
Titan embedding call. It sends only fixed setup text, never the dataset. It writes
`results/setup-verification.json` and returns a nonzero exit code if anything is blocked.
Model invocations may incur small AWS charges. Import probes run in a temporary working
directory with `COGNEE_ENV_FILE` explicitly pointing to an empty temporary file, so
Cognee cannot load the project `.env` through its package-directory fallback. Probe
telemetry is disabled and LiteLLM uses its bundled model-cost map. Cold import checks
allow up to five minutes on slow hosts.
Failure output contains exception types/AWS error codes, without raw credential-bearing
messages. Inspect service logs locally when diagnosing infrastructure failures.

## Compatibility and troubleshooting

- Neo4j Community has one application database per instance. Two containers and volumes
  provide isolation; no Enterprise multi-database feature is assumed.
- Cognee 1.6.14 has a native LanceDB adapter; Mem0 uses Qdrant for vectors;
  optional Mem0 graph features and their extras need separate assessment next phase.
- Graphiti stores graph data and embedding properties in Neo4j; the pinned native
  search uses cosine similarity over stored properties. Qdrant remains configured
  for Mem0, and Cognee uses its local LanceDB store.
- The Cognee smoke tests passed the pinned stack's ingestion, `CHUNKS` retrieval,
  and scoped graph inspection. These checks do not establish production throughput.
- If dependency resolution fails, retain the resolver error and use isolated framework
  environments after documenting the conflict; do not force installation with `--no-deps`.
- A missing Docker named pipe means Docker Desktop's Linux engine is unavailable.
  Start Docker Desktop and resolve its host/WSL requirements before retrying. Do not
  delete existing containers or volumes to repair it.
- Missing environment variables produce blocked checks. Merge `.env.example` keys into
  your existing `.env`. An unavailable model or AWS credentials blocks only those checks.
- Health checks and image runtime behavior must be validated on a running Linux engine;
  a valid Compose file alone does not establish connectivity.

## Official references checked

- [Cognee metadata and installation](https://pypi.org/project/cognee/1.6.14/)
- [Mem0 package](https://pypi.org/project/mem0ai/2.2.1/)
- [Graphiti package](https://pypi.org/project/graphiti-core/0.32.1/)
- [PyPI package metadata API](https://docs.pypi.org/api/json/)
- [OpenCode installation](https://opencode.ai/docs/) and [providers](https://opencode.ai/docs/providers/)
- [Qdrant installation](https://qdrant.tech/documentation/operations/installation/)
- [Neo4j Docker](https://neo4j.com/docs/operations-manual/current/docker/introduction/)
- [SeaweedFS S3 authentication](https://github.com/seaweedfs/seaweedfs/wiki/Amazon-S3-API)
- [Bedrock Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html)
- [Nemotron model ID and supported APIs](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-nvidia-nemotron-super-3-120b.html)
- [Titan embedding request format](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html)

See `configs/setup-status.md` for actual execution results and unresolved blockers.
# Graphiti retrieval and inspection (Step 4.5.3)

The completed Graphiti run `graphiti-full-20261217-a709d53e` is opened read only from its validated ingestion report and the dedicated Neo4j endpoint on port 7688. The provider checks all persisted episode IDs, source hashes, URIs and original timestamps before search. The pilot run can be selected by its run ID. Opening either run never ingests episodes.

```powershell
.\.venv\Scripts\python.exe scripts\search_graphiti.py --run-id graphiti-full-20261217-a709d53e --query "What happens when a payment fails?" --top-k 5
.\.venv\Scripts\python.exe scripts\search_graphiti.py --run-id graphiti-full-20261217-a709d53e --smoke --output results/graphiti-retrieval-smoke.json
.\.venv\Scripts\python.exe scripts\search_graphiti.py --run-id graphiti-full-20261217-a709d53e --query "inventory reservation expiry" --strategy valid_at --as-of 2026-04-07T12:00:00+00:00 --top-k 10
.\.venv\Scripts\python.exe scripts\inspect_graphiti.py --run-id graphiti-full-20261217-a709d53e --summary
.\.venv\Scripts\python.exe scripts\inspect_graphiti.py --run-id graphiti-full-20261217-a709d53e --export-json results/graphiti-knowledge-graph.json
```

`search_graphiti.py` accepts `--strategy edge_hybrid_rrf|current_valid|valid_at`, `--as-of` for `valid_at`, `--top-k` (1-100), `--json`, `--output`, and `--persist-artifact` (SeaweedFS). Search results are persisted relationship evidence, not generated answers. The default uses Graphiti's native edge hybrid BM25/vector RRF. Native `current_valid` and `valid_at` apply `valid_at <= reference` and `(invalid_at IS NULL OR invalid_at > reference)` before ranking. They use only the SDK's stored relationship timestamps; facts lacking `valid_at` are excluded. `expired_at` is reported but does not change historical validity selection. Native RRF without a temporal strategy can return invalidated facts. Graphiti returns native RRF scores through `search_`; scores are preserved, not recalculated. This adapter uses no additional model or reranker.

`inspect_graphiti.py` accepts `--entity`, `--relationship-type`, and `--temporal-status current|historical|unknown` to filter graph export. The export includes full graph summary and separate displayed counts. `RELATES_TO` edges are semantic facts; `MENTIONS` and other native edges are structural. Inspection uses Neo4j reads only and makes no model calls. Scoped reset remains unsupported for retained completed runs.

The five public-source smoke queries and temporal comparison are functionality checks, not formal benchmark scores. Model token counts remain unknown where Bedrock does not report usage. The inspection export is intended for a future dashboard; no dashboard is included in this step.
