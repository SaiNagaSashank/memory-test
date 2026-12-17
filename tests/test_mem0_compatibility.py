import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models.bedrock_client import bearer_session
from src.providers.mem0_bedrock import Mem0BedrockEmbedding, Mem0BedrockLLM, RequestStats


def test_bearer_session_isolation():
    first = bearer_session("us-east-1", "first-test-token")
    second = bearer_session("ap-south-1", "second-test-token")
    assert first._session.get_auth_token(signing_name="bedrock").token == "first-test-token"
    assert second._session.get_auth_token(signing_name="bedrock").token == "second-test-token"
    assert first.client("bedrock-runtime").meta.region_name == "us-east-1"
    assert second.client("bedrock-runtime").meta.region_name == "ap-south-1"


def test_response_parsing_and_usage():
    llm = object.__new__(Mem0BedrockLLM)
    llm._setup(0)
    llm.client = SimpleNamespace(generate=lambda prompt, system=None: SimpleNamespace(
        text='{"memory":[{"text":"Prefers Python"}]}',
        usage=SimpleNamespace(input_tokens=12, output_tokens=5), sdk_retries=1))
    result = llm.generate_response([{"role": "user", "content": "sample"}],
                                   response_format={"type": "json_object"})
    assert json.loads(result)["memory"][0]["text"] == "Prefers Python"
    assert vars(llm.stats)["input_tokens"] == 12
    assert llm.stats.retries == 1


def test_invalid_json_is_rejected():
    llm = object.__new__(Mem0BedrockLLM)
    llm._setup(0)
    llm.client = SimpleNamespace(generate=lambda *args, **kwargs: SimpleNamespace(
        text="invalid", usage=None, sdk_retries=0))
    with pytest.raises(ValueError, match="valid memory JSON"):
        llm.generate_response([{"role": "user", "content": "sample"}],
                              response_format={"type": "json_object"})


def test_extra_text_after_memory_json_is_normalized():
    llm = object.__new__(Mem0BedrockLLM)
    llm._setup(0)
    llm.client = SimpleNamespace(generate=lambda *args, **kwargs: SimpleNamespace(
        text='{"memory":[{"text":"Uses Redis"}]}\nAdditional explanation',
        usage=None, sdk_retries=0))
    result = llm.generate_response([{"role": "user", "content": "sample"}],
                                   response_format={"type": "json_object"})
    assert json.loads(result)["memory"][0]["text"] == "Uses Redis"


def test_embedding_dimensions():
    embedder = object.__new__(Mem0BedrockEmbedding)
    embedder._setup(0)
    embedder.client = SimpleNamespace(embed=lambda text: SimpleNamespace(
        vector=[0.1] * 1024, usage=None, sdk_retries=0))
    assert len(embedder.embed("sample")) == 1024


@pytest.mark.skipif(os.getenv("RUN_MEM0_INTEGRATION") != "1", reason="live Mem0 probe requires RUN_MEM0_INTEGRATION=1")
def test_live_mem0_probe():
    root = Path(__file__).parents[1]
    result = subprocess.run([sys.executable, "scripts/verify_mem0.py"], cwd=root,
                            capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, f"Mem0 probe failed with exit code {result.returncode}"
    assert json.loads(result.stdout)["status"] == "PASS"
