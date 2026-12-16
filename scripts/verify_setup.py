"""Initial setup checks only. Exit nonzero if any check is blocked or fails."""
import importlib.metadata
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    'cognee': 'cognee', 'mem0ai': 'mem0', 'graphiti-core': 'graphiti_core',
    'boto3': 'boto3', 'qdrant-client': 'qdrant_client', 'neo4j': 'neo4j',
    'streamlit': 'streamlit', 'plotly': 'plotly', 'pyvis': 'pyvis',
    'pandas': 'pandas', 'numpy': 'numpy', 'python-dotenv': 'dotenv',
    'pydantic': 'pydantic', 'pytest': 'pytest', 'httpx': 'httpx',
    'tenacity': 'tenacity', 'rich': 'rich',
}


class SetupBlocked(RuntimeError):
    """A diagnostic written by this script, safe to present without redaction."""


def command(args, timeout=120, **kwargs):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, **kwargs)


def require(condition, message):
    if not condition:
        raise SetupBlocked(message)


def main():
    os.chdir(ROOT)
    results = []

    def check(name, function):
        try:
            detail = function()
            row = dict(check=name, status='PASS', detail=detail or 'verified')
        except Exception as error:
            # Never print exception messages: SDK URLs and framework errors may contain secrets.
            code = getattr(error, 'response', {}).get('Error', {}).get('Code')
            detail = str(error) if isinstance(error, SetupBlocked) else code or type(error).__name__
            row = dict(check=name, status='BLOCKED', detail=detail)
        results.append(row)
        print(f"{row['status']:7} {name}: {row['detail']}")

    def venv():
        require(sys.prefix != sys.base_prefix, 'Use the project virtual environment')
        require(Path(sys.prefix).resolve() == (ROOT / '.venv').resolve(), 'Wrong virtual environment')
        return sys.version.split()[0]

    check('project virtual environment', venv)

    def load_environment():
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env', override=False)
        load_dotenv(ROOT / '.env.setup', override=False)
    check('environment loading', load_environment)

    # Imports run outside the project so Cognee cannot automatically discover project .env.
    with tempfile.TemporaryDirectory() as directory:
        empty_env = Path(directory) / '.env'
        empty_env.touch()
        probe_env = os.environ.copy()
        probe_env.update(COGNEE_ENV_FILE=str(empty_env), TELEMETRY_DISABLED='1',
                         LITELLM_LOCAL_MODEL_COST_MAP='True')
        for package, module in PACKAGES.items():
            def probe(package=package, module=module):
                version = importlib.metadata.version(package)
                proc = command([sys.executable, '-c', f'import {module}'], cwd=directory,
                               env=probe_env, timeout=300)
                require(proc.returncode == 0, 'Import failed')
                return version
            check(f'import {package}', probe)

    def consistency():
        require(command([sys.executable, '-m', 'pip', 'check']).returncode == 0, 'pip check failed')
    check('dependency consistency', consistency)

    def docker():
        require(command(['docker', 'info']).returncode == 0, 'Docker engine unavailable')
        proc = command(['docker', 'compose', '--env-file', '.env.setup', 'ps', '--format', 'json', '--all'])
        require(proc.returncode == 0, 'Compose unavailable')
        raw = proc.stdout.strip()
        rows = json.loads(raw) if raw.startswith('[') else [json.loads(line) for line in raw.splitlines()]
        services = {row['Service']: row for row in rows}
        for service in ('qdrant', 'neo4j-cognee', 'neo4j-graphiti', 'seaweedfs'):
            row = services.get(service, {})
            require(row.get('State') == 'running' and row.get('Health') == 'healthy',
                    f'{service} is missing, stopped or unhealthy')
        return '4 services running and healthy'
    check('Docker infrastructure', docker)

    def qdrant():
        from qdrant_client import QdrantClient
        client = QdrantClient(url=os.getenv('QDRANT_URL', 'http://127.0.0.1:16333'),
                              api_key=os.getenv('QDRANT_API_KEY') or None, timeout=10)
        try:
            client.get_collections()
        finally:
            client.close()
    check('Qdrant REST', qdrant)

    def neo4j(prefix):
        from neo4j import GraphDatabase
        with GraphDatabase.driver(os.environ[prefix + 'URI'],
                                  auth=(os.getenv(prefix + 'USER', 'neo4j'), os.environ[prefix + 'PASSWORD']),
                                  connection_timeout=5) as driver:
            with driver.session(default_access_mode='READ') as session:
                require(session.run('RETURN 1 AS ok').single()['ok'] == 1, 'Unexpected query result')
    check('Neo4j Cognee read query', lambda: neo4j('NEO4J_'))
    check('Neo4j Graphiti read query', lambda: neo4j('GRAPHITI_NEO4J_'))

    def s3():
        import boto3
        from botocore.config import Config
        client = boto3.client('s3', endpoint_url=os.environ['S3_ENDPOINT_URL'],
                              aws_access_key_id=os.environ['S3_ACCESS_KEY_ID'],
                              aws_secret_access_key=os.environ['S3_SECRET_ACCESS_KEY'],
                              region_name='us-east-1', config=Config(
                                  signature_version='s3v4', s3={'addressing_style': 'path'},
                                  connect_timeout=5, read_timeout=10,
                                  retries={'total_max_attempts': 2, 'mode': 'standard'}))
        bucket = 'setup-check-' + uuid.uuid4().hex
        created = False
        try:
            client.create_bucket(Bucket=bucket)
            created = True
            client.put_object(Bucket=bucket, Key='probe', Body=b'setup-check')
            with client.get_object(Bucket=bucket, Key='probe')['Body'] as body:
                require(body.read() == b'setup-check', 'S3 roundtrip mismatch')
        finally:
            try:
                if created:
                    try:
                        client.delete_object(Bucket=bucket, Key='probe')
                    finally:
                        client.delete_bucket(Bucket=bucket)
            finally:
                client.close()
    check('SeaweedFS S3 roundtrip and cleanup', s3)

    def sqlite():
        path = Path(os.getenv('SQLITE_PATH', 'results/evaluation.sqlite3'))
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as connection:
            require(connection.execute('SELECT 1').fetchone() == (1,), 'SQLite query failed')
        return sqlite3.sqlite_version
    check('SQLite', sqlite)

    def opencode():
        local = ROOT / '.tools/opencode/node_modules/.bin/opencode.cmd'
        executable = str(local) if local.exists() else shutil.which('opencode')
        require(executable, 'OpenCode unavailable')
        proc = command([executable, '--version'])
        require(proc.returncode == 0, 'OpenCode failed')
        return proc.stdout.strip()
    check('OpenCode CLI', opencode)

    def aws_client():
        import boto3
        from botocore.config import Config
        session = boto3.Session(profile_name=os.getenv('AWS_PROFILE') or None,
                                region_name=os.getenv('AWS_REGION') or os.getenv('AWS_DEFAULT_REGION'))
        config = Config(connect_timeout=5, read_timeout=60,
                        retries={'total_max_attempts': 2, 'mode': 'adaptive'})
        # Botocore natively reads AWS_BEARER_TOKEN_BEDROCK for Bedrock Runtime.
        # API keys do not supply IAM credentials and cannot authenticate to STS.
        if not os.getenv('AWS_BEARER_TOKEN_BEDROCK', '').strip():
            require(session.get_credentials() is not None, 'AWS credentials unavailable')
        return session, config

    llm_verified = False

    def authentication():
        if os.getenv('AWS_BEARER_TOKEN_BEDROCK', '').strip():
            llm()
            return 'Bedrock bearer token authenticated by LLM invocation; STS bypassed'
        session, config = aws_client()
        with closing(session.client('sts', config=config)) as client:
            client.get_caller_identity()

    def llm():
        nonlocal llm_verified
        if llm_verified:
            return 'verified by authentication invocation'
        session, config = aws_client()
        with closing(session.client('bedrock-runtime', config=config)) as client:
            response = client.converse(
                modelId=os.getenv('BEDROCK_LLM_MODEL_ID', 'nvidia.nemotron-super-3-120b'),
                messages=[{'role': 'user', 'content': [{'text': 'Reply OK.'}]}],
                inferenceConfig={'maxTokens': 32})
            require(bool(response['output']['message']['content']), 'Empty model response')
        llm_verified = True
    check('AWS authentication', authentication)
    check('Bedrock LLM invocation', llm)

    def embedding():
        session, config = aws_client()
        require(int(os.getenv('EMBEDDING_DIMENSIONS', '1024')) == 1024, 'Expected 1024 dimensions')
        with closing(session.client('bedrock-runtime', config=config)) as client:
            response = client.invoke_model(
                modelId=os.getenv('BEDROCK_EMBEDDING_MODEL_ID', 'amazon.titan-embed-text-v2:0'),
                contentType='application/json', accept='application/json',
                body=json.dumps({'inputText': 'Setup check.', 'dimensions': 1024, 'normalize': True}))
            with response['body'] as body:
                vector = json.load(body)['embedding']
            require(len(vector) == 1024, 'Embedding length mismatch')
        return '1024 dimensions verified'
    check('Bedrock embedding invocation', embedding)
    target = ROOT / 'results/setup-verification.json'
    target.write_text(json.dumps(results, indent=2), encoding='utf-8')
    return int(any(row['status'] != 'PASS' for row in results))


if __name__ == '__main__':
    sys.exit(main())
