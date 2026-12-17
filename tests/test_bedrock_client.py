"""Test response handling without making AWS calls."""

from io import BytesIO
import json
from unittest.mock import Mock

from botocore.exceptions import ClientError, ReadTimeoutError
from pydantic import BaseModel, ConfigDict
import pytest

from src.models import BedrockClient, BedrockError


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str


def converse_response(text: str, **extra) -> dict:
    return {"output": {"message": {"content": [{"reasoningContent": {}}, {"text": text}]}}, **extra}


def client_error(code: str, message: str, retries: int = 0) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message},
                        "ResponseMetadata": {"RetryAttempts": retries}}, "Converse")


@pytest.fixture
def runtime(monkeypatch):
    session = Mock()
    factory = Mock(return_value=session)
    monkeypatch.setattr("src.models.bedrock_client.boto3.Session", factory)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-bearer")
    client = BedrockClient("us-east-1", total_attempts=2)
    try:
        yield client, session.client.return_value, session, factory
    finally:
        client.close()


def test_converse_parsing_and_bearer_setup(runtime):
    client, sdk, session, factory = runtime
    sdk.converse.return_value = converse_response("OK", usage={"inputTokens": 9, "outputTokens": 2, "totalTokens": 11},
                                                 ResponseMetadata={"RetryAttempts": 1})
    generated = client.generate("test")
    assert (generated.text, generated.usage.total_tokens, generated.sdk_retries) == ("OK", 11, 1)
    factory.assert_called_once_with(region_name="us-east-1")
    kwargs = session.client.call_args.kwargs
    assert kwargs["service_name"] == "bedrock-runtime"
    assert kwargs["config"].retries == {"mode": "adaptive", "total_max_attempts": 2}
    assert "aws_access_key_id" not in kwargs
    session.get_credentials.assert_not_called()
    assert sdk.converse.call_args.kwargs["modelId"] == "nvidia.nemotron-super-3-120b"


def test_native_json_schema(runtime):
    client, sdk, *_ = runtime
    sdk.converse.return_value = converse_response('{"label":"alpha"}')
    result = client.generate_json("Extract label", Example)
    assert result.value.label == "alpha" and result.mode == "native"
    assert result.generation.usage is None
    schema = sdk.converse.call_args.kwargs["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
    assert json.loads(schema)["properties"]["label"]["type"] == "string"
    assert sdk.converse.call_count == 1


def test_unsupported_schema_fallback_validates_with_bounded_retry(runtime):
    client, sdk, *_ = runtime
    sdk.converse.side_effect = [
        client_error("ValidationException", "Model does not support structured output"),
        converse_response('{"wrong":"alpha"}'),
        converse_response('{"label":"alpha"}'),
    ]
    result = client.generate_json("Extract label", Example, validation_attempts=2)
    assert result.mode == "validated_json" and result.malformed_responses == 1
    assert result.value.label == "alpha" and sdk.converse.call_count == 3
    assert "outputConfig" not in sdk.converse.call_args.kwargs


def test_malformed_responses_are_not_reported_as_success(runtime):
    client, sdk, *_ = runtime
    sdk.converse.return_value = converse_response('{"unknown":"alleged-secret"}')
    with pytest.raises(BedrockError, match="InvalidNativeJSON") as error:
        client.generate_json("Extract label", Example)
    assert "alleged-secret" not in str(error.value)
    sdk.converse.reset_mock()
    sdk.converse.side_effect = [
        client_error("ValidationException", "Structured output not supported"),
        converse_response("not JSON"), converse_response("still not JSON"),
    ]
    with pytest.raises(BedrockError, match="InvalidJSONAfter2Attempts"):
        client.generate_json("Extract label", Example)
    assert sdk.converse.call_count == 3


def test_service_errors_do_not_trigger_schema_fallback(runtime):
    client, sdk, *_ = runtime
    sdk.converse.side_effect = client_error("ThrottlingException", "sensitive detail", 1)
    with pytest.raises(BedrockError, match="ThrottlingException") as error:
        client.generate_json("Extract label", Example)
    assert error.value.retries == 1 and sdk.converse.call_count == 1
    assert "sensitive detail" not in str(error.value)
    sdk.converse.side_effect = ReadTimeoutError(endpoint_url="https://sensitive.test")
    with pytest.raises(BedrockError, match="ReadTimeoutError") as error:
        client.generate("test")
    assert "sensitive.test" not in str(error.value)


def test_titan_batch_order_dimensions_and_usage(runtime):
    client, sdk, *_ = runtime
    bodies = [BytesIO(json.dumps({"embedding": [number] * 1024, "inputTextTokenCount": 3}).encode())
              for number in (0.1, 0.2)]
    sdk.invoke_model.side_effect = [{"body": body} for body in bodies]
    results = client.embed_batch(["first", "second"])
    assert [result.vector[0] for result in results] == [0.1, 0.2]
    assert all(len(result.vector) == 1024 and result.usage.input_tokens == 3 for result in results)
    assert all(result.usage.output_tokens is None for result in results)
    sent = [json.loads(call.kwargs["body"]) for call in sdk.invoke_model.call_args_list]
    assert [body["inputText"] for body in sent] == ["first", "second"]
    assert [body["dimensions"] for body in sent] == [1024, 1024]
    assert all(body.closed for body in bodies)


@pytest.mark.parametrize("vector,code", [([0] * 512, "Expected1024Got512"),
                                          ([True] + [0] * 1023, "InvalidVectorValue")])
def test_titan_rejects_invalid_vectors(runtime, vector, code):
    client, sdk, *_ = runtime
    sdk.invoke_model.return_value = {"body": BytesIO(json.dumps({"embedding": vector}).encode())}
    with pytest.raises(BedrockError, match=code):
        client.embed("text")
