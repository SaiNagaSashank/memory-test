# Agent Memory Evaluation: initial setup

This phase prepares Cognee OSS, Mem0 OSS and Graphiti OSS with OpenCode, AWS Bedrock,
Qdrant, Neo4j Community and SeaweedFS. No adapters, ingestion, benchmarks or dashboard
logic are implemented. The existing evaluation dataset is in `datasets/` (renamed
from `dataset/` by the user during setup). Its content is preserved. Never ingest
private evaluation ground truth.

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
AWS uses the standard SDK credential provider chain, optionally `AWS_PROFILE` and
`AWS_REGION`. No AWS credentials are generated or permissions changed by this project.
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
- Cognee 1.6.14 publishes a `neo4j` extra but no `qdrant` extra. Its Qdrant
  integration requires investigation of the appropriate community adapter in the
  next phase; installing `qdrant-client` alone does not prove Cognee backend support.
  Mem0 uses Qdrant for vectors;
  optional Mem0 graph features and their extras need separate assessment next phase.
- Graphiti stores graph and vector indexes in Neo4j; Qdrant is not assumed to be a
  native Graphiti backend. Collection names for Cognee/Mem0 are reserved in `.env.example`;
  collections are not created until approved integration work.
- A successful Bedrock SDK call does not prove that every framework supports Nemotron,
  Titan, structured output or tool calling. Provider configuration and compatibility
  remain next-phase work. No framework adapters have been added.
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
