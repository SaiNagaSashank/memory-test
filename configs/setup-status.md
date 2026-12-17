# Initial setup execution record

Date: 2026-12-16 (Asia/Calcutta). Initial setup only; no later phase is implemented.

## Environment inspection

Windows 10 build 19045, x64. Initially available: Node.js 24.19.0, npm 11.17.0,
AWS CLI 2.38.4, Git 2.55.0.windows.4, Docker 29.8.2 and Compose 5.6.0.
The Microsoft Store Python alias was unusable. Python launcher listed Python 3.14
and a missing Python 3.12 executable. Python 3.11.9 was installed privately under
`.tools/python311`, then used to create `.venv`. Packaging tools were upgraded to
pip 26.3.1, setuptools 84.2.1 and wheel 0.48.0.

OpenCode 2.5.1 was installed locally under `.tools/opencode`; `--version` passed.
The installed binary contains its Amazon Bedrock provider, which is also documented
in the official provider documentation. Listing configured models worked but did
not list Bedrock without a configured account. No provider connection, memory plugin
or memory integration was added.

Docker Desktop was initially stopped and was started without administrator access.
It restored existing unrelated `agent-memory-*` containers. Those containers and
volumes were preserved. Their Qdrant/S3 ports were occupied, so the new project's
ports are 16333, 16334 and 18333. Existing pinned image caches allowed reuse of
Qdrant 1.20.3 and SeaweedFS 4.57. Neo4j is pinned to 5.26.12-community.

## Files and directories

Created `.venv/`, `.tools/`, `.cache/`, `.env.example`, ignored `.env.setup`,
`.gitignore`, `docker-compose.yml`, `requirements.in`, `requirements.txt`, `README.md`,
`infrastructure/filer.toml`, ignored `infrastructure/s3.json`,
`scripts/configure_s3.py`, `scripts/verify_setup.py`, `scripts/opencode.ps1`,
and this execution record. Empty placeholders exist in `configs/`, `datasets/`,
`src/providers/`, `src/harness/`, `src/storage/`, `src/evaluation/`, `dashboard/`,
`tests/`, `results/`, and `logs/`. Runtime SQLite and verification output live in
ignored `results/`.

The original dataset contained 132 files. The user moved `dataset/` to `datasets/`
during setup and explicitly confirmed that destination. The agent did not move or
edit dataset content; `datasets/.gitkeep` is the added scaffold placeholder. `prompt.txt` and
`.env` were preserved. `.env` has non-Compose syntax at line 3 and no standard AWS
credential variable names; Compose commands explicitly use `.env.setup`. The
generated local service credentials are excluded from Git and have not been logged.

## Compatibility decisions

Python 3.11 satisfies the published Python requirements of the selected framework
releases. Cognee 1.6.14 uses its native LanceDB vector adapter, pinned here at
LanceDB 0.39.0. Qdrant remains installed and configured for Mem0. Graphiti uses
Neo4j graph and vector storage. Two Neo4j Community instances provide graph
isolation between Cognee and Graphiti.

`requirements.txt` records 204 installed distribution versions for Windows/Python 3.11,
including packaging tools. All required imports passed individually. Cognee's first
cold import exceeded the original 120-second probe timeout; its isolated retry passed.
The final verifier explicitly sets an empty `COGNEE_ENV_FILE`, disables probe telemetry,
uses LiteLLM's bundled cost map and allows 300 seconds for cold imports.
`pip check` passed with no dependency conflicts.

| Required dependency | Installed version |
|---|---|
| cognee | 1.6.14 |
| mem0ai | 2.2.1 |
| graphiti-core | 0.32.1 |
| boto3 | 1.45.1 |
| qdrant-client | 1.20.1 |
| neo4j | 5.28.8 |
| streamlit | 1.68.0 |
| plotly | 7.2.0 |
| pyvis | 0.3.2 |
| pandas | 3.1.2 |
| numpy | 2.4.6 |
| python-dotenv | 1.2.4 |
| pydantic | 2.14.4 |
| pytest | 9.2.0 |
| httpx | 0.29.0 |
| tenacity | 9.2.1 |
| rich | 15.0.0 |

See the final verification results below for installation and connectivity status.

## Verification

Python scripts passed compilation. Compose passed `config --quiet` with `.env.setup`.
Qdrant returned HTTP 200 for `/readyz` and `/collections`. Qdrant and SeaweedFS
container health checks passed. SeaweedFS master, volume and filer HTTP probes passed
after correcting the health check to IPv4. SQLite 3.45.1 returned `SELECT 1` successfully.
An additional AWS CLI S3 API probe successfully created a temporary bucket, wrote and
inspected a temporary object, then deleted the object and bucket. The Python verifier
separately validates boto3 byte-for-byte reads and cleanup.

Neo4j's original Java CLI health probes exceeded their 10-second timeout during
resource-constrained startup. Compose now uses lightweight HTTP probes, with actual
authenticated Bolt read queries left to the verifier. Both instances have explicit
development heap, page-cache and container memory limits.
The first startup exceeded Compose's five-minute wait, but both Neo4j containers
subsequently became healthy. README uses a ten-minute wait for constrained hosts.
All four project containers are running and healthy. Direct Qdrant Python SDK
collection listing and authenticated read queries against both Neo4j instances passed
using IPv4 endpoints. `localhost` timed out on this host, so configuration uses
`127.0.0.1`. The original Qdrant probe incorrectly assumed context-manager support;
it now closes the client explicitly.

The initial setup's standard AWS CLI credential-chain check returned `NoCredentials`.
No credentials were created and no AWS permissions were changed. That setup check
preceded bearer-token verification; Bedrock model access and dimensions are verified
in the Step 4.3.1 run below.

Final execution of `.venv/Scripts/python.exe -u scripts/verify_setup.py` completed
with exit code 1, correctly reflecting three blocked AWS checks. The JSON evidence
is saved in ignored `results/setup-verification.json`.

| Final check | Result |
|---|---|
| Project virtual environment | PASS: Python 3.11.9 |
| All 17 required package imports | PASS |
| Dependency consistency | PASS: pip check |
| Environment loading | PASS; legacy .env parsing warning is documented |
| Docker infrastructure | PASS: all four project containers running and healthy |
| Qdrant REST via Python client | PASS |
| Cognee Neo4j authenticated read | PASS |
| Graphiti Neo4j authenticated read | PASS |
| SeaweedFS via boto3 | PASS: temporary bucket/object write, byte-for-byte read, cleanup |
| SQLite | PASS: 3.45.1 |
| OpenCode CLI | PASS: 2.5.1 |
| AWS authentication | BLOCKED: AWS credentials unavailable |
| Bedrock Nemotron invocation | BLOCKED: AWS credentials unavailable; no model call executed |
| Bedrock Titan invocation and 1024 dimensions | BLOCKED: AWS credentials unavailable; output dimensions unverified |

Total: 27 passed checks and 3 blocked checks. No skipped or unexecuted model check
is counted as successful. The remaining external prerequisite is an existing AWS
credential session with model access in the configured region. After that is available,
rerun the verifier to test both model IDs and the embedding length. Do not infer model
access from the installed SDK or the official model documentation alone.

At the end of initial setup, no adapters, ingestion pipelines, memory plugins,
metrics, benchmarks, dashboard functionality or dataset generation had been
implemented. The later Step 4.3.1 compatibility work is recorded below.

## Reproduction

Follow README commands to create `.venv`, install `requirements.txt`, configure
`.env.setup`, write the ignored S3 credentials, start Compose and run
`scripts/verify_setup.py`. All Compose commands need `--env-file .env.setup` on this
machine. Shutdown with `docker compose --env-file .env.setup down`, preserving volumes.

## Step 4.3.1 LanceDB compatibility run

The Cognee compatibility probe uses LanceDB instead of the incompatible
community Qdrant adapter. Cognee remains pinned at 1.6.14 and LiteLLM was not
changed. LanceDB 0.39.0 was already installed and was confirmed compatible with
Cognee's bundled `LanceDBAdapter`; its exact version is pinned in
`requirements.in` and `requirements.txt`.

The live run used a unique temporary `.cache/cognee-vectors` directory, isolated
SQLite and local files, and one unique dataset on the dedicated Cognee Neo4j
instance. It verified the resolved `LanceDBAdapter`, 1024-dimensional rows in
five LanceDB collections, eight vector results, source metadata, three expected
entities and ten dataset-scoped relationships in Neo4j, and one relevant result
from Cognee `CHUNKS` search. Cognee deleted the dataset. Follow-up checks found
no remaining probe vector rows or dataset-scoped graph records, and the temporary
local state was removed. No dataset corpus was ingested.

Neo4j Community does not support Cognee's per-dataset database creation, so the
single-user smoke test disables Cognee backend access control. Isolation is
provided by its unique dataset and dedicated temporary LanceDB path; cleanup
uses the dataset source references. No additional Docker container was started.

| Verification | Result |
|---|---|
| Required live checks | 18 PASS, 0 FAIL, 0 BLOCKED, 0 SKIPPED |
| Bedrock bearer authentication and Nemotron call | PASS |
| Titan embedding model and dimensions | PASS: 1024 |
| Native Cognee structured extraction | PASS |
| Cognee pipeline | PASS: synthetic document added and cognified |
| Actual vector engine and persistent store | PASS: LanceDB 0.39.0, isolated filesystem path |
| LanceDB vector insertion and retrieval | PASS: five collections, eight direct vector hits |
| Neo4j graph construction | PASS: three expected entities, ten source-scoped relationships |
| Cognee retrieval | PASS: `CHUNKS` search returned relevant evidence |
| Scoped cleanup | PASS: Neo4j, LanceDB, SQLite and temporary files |
| Requested unit tests | PASS: 56 tests |
| Dependency consistency | PASS: `pip check` |

Reproduce from PowerShell with AWS bearer access and the dedicated Neo4j service:

```powershell
docker compose --env-file .env.setup up -d --no-deps --wait --wait-timeout 600 neo4j-cognee
.\.venv\Scripts\python.exe scripts/verify_cognee.py
$testTmp = Join-Path '.cache' ('pytest-cognee-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -q --basetemp $testTmp tests/test_bedrock_client.py tests/test_cognee_config.py tests/test_cognee_compatibility.py tests/test_provider_interface.py tests/test_seaweedfs_storage.py
```
