from unittest.mock import MagicMock, patch

import boto3
import pytest
from botocore.stub import Stubber

from arc_agi_benchmarking.adapters.bedrock import BedrockAdapter
from arc_agi_benchmarking.schemas import ModelConfig
from arc_agi_benchmarking.utils.preflight import validate_api_key
from arc_agi_benchmarking.utils.task_utils import read_models_config


@pytest.fixture
def adapter():
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-west-2",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )
    with patch(
        "arc_agi_benchmarking.adapters.bedrock.boto3.client", return_value=client
    ):
        instance = BedrockAdapter(
            "amazon-ergo-1-0-bedrock", request_limiter=MagicMock()
        )
    instance.request_limiter.acquire.return_value = 0
    return instance


def payload(stop="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "[[1, 2]]"}]}},
        "stopReason": stop,
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokens": 100,
            "cacheWriteInputTokens": 20,
        },
        "metrics": {"latencyMs": 1},
    }


def test_prediction_maps_request_to_scored_attempt_with_usage_and_cost(adapter):
    adapter.model_config.kwargs["stream"] = False
    expected = {
        "modelId": "us.amazon.ergo-1.0",
        "messages": [{"role": "user", "content": [{"text": "Solve"}]}],
        "inferenceConfig": {"maxTokens": 8192},
    }
    with Stubber(adapter.client) as stub:
        stub.add_response("converse", payload(), expected)
        result = adapter.make_prediction(
            "Solve", task_id="task", test_id="config", pair_index=0
        )
        stub.assert_no_pending_responses()
    assert result.answer == [[1, 2]]
    assert result.metadata.task_id == "task"
    assert result.metadata.usage.prompt_tokens == 130
    assert result.metadata.usage.total_tokens == 135
    assert result.metadata.usage.prompt_tokens_details.cache_read_tokens == 100
    assert result.metadata.usage.prompt_tokens_details.cache_creation_tokens == 20
    # All 130 input tokens use regular input pricing, including cache reads/writes.
    assert result.metadata.cost.prompt_cost == pytest.approx(0.000143)
    assert result.metadata.cost.completion_cost == pytest.approx(0.0000165)
    assert result.metadata.cost.total_cost == pytest.approx(0.0001595)
    adapter.request_limiter.acquire.assert_called_once()


@pytest.mark.parametrize("missing", ["stopReason", "usage"])
def test_nonstream_missing_terminal_status_or_usage_remains_retryable(adapter, missing):
    adapter.model_config.kwargs["stream"] = False
    response = payload()
    del response[missing]
    # Bypass SDK response validation to exercise an incomplete provider response.
    with patch.object(adapter.client, "converse", return_value=response):
        with pytest.raises(RuntimeError, match="incomplete prediction"):
            adapter.make_prediction("Solve")


@pytest.mark.parametrize(
    "stop,usage,error_event,passes",
    [
        ("end_turn", True, False, True),
        ("stop_sequence", True, False, True),
        ("max_tokens", True, False, True),
        (None, True, False, False),
        ("unknown", True, False, False),
        ("end_turn", False, False, False),
        ("end_turn", True, True, False),
    ],
)
def test_stream_retries_only_incomplete_or_failed_requests(
    adapter, stop, usage, error_event, passes
):
    events = [{"contentBlockDelta": {"delta": {"text": "[[1, 2]]"}}}]
    if stop:
        events.append({"messageStop": {"stopReason": stop}})
    if usage:
        events.append(
            {
                "metadata": {
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}
                }
            }
        )
    if error_event:
        events.append({"modelStreamErrorException": {"message": "broken"}})
    stream = MagicMock()
    stream.__iter__.return_value = iter(events)
    adapter.client = MagicMock()
    adapter.client.converse_stream.return_value = {"stream": stream}
    if passes:
        result = adapter.make_prediction("Solve", pair_index=0)
        assert result.answer == [[1, 2]]
        assert result.metadata.usage.total_tokens == 15
    else:
        with pytest.raises(RuntimeError):
            adapter.make_prediction("Solve", pair_index=0)
    stream.close.assert_called_once()
    adapter.request_limiter.acquire.assert_called_once()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "stop,text,expected",
    [
        ("end_turn", "[[1, 2]]", [[1, 2]]),
        ("max_tokens", "[[1, 2]]", [[1, 2]]),
        ("max_tokens", "[[1,", []),
        ("end_turn", "", []),
        ("content_filtered", "[[1, 2]]", []),
        ("guardrail_intervened", "[[1, 2]]", []),
        ("model_context_window_exceeded", "", []),
    ],
)
def test_completed_outcome_is_saved_once_with_usage_and_cost(
    adapter, tmp_path, streaming, stop, text, expected
):
    import json
    from main import main_cli

    config = adapter.model_config
    config.kwargs["stream"] = streaming
    response = payload(stop)
    response["output"]["message"]["content"] = [{"text": text}]
    stream = MagicMock()
    stream.__iter__.return_value = iter([
        {"contentBlockDelta": {"delta": {"text": text}}},
        {"messageStop": {"stopReason": stop}},
        {"metadata": {"usage": response["usage"]}},
    ])
    task = {
        "train": [{"input": [[1]], "output": [[1]]}],
        "test": [{"input": [[2]], "output": [[1, 2]]}],
    }
    data = tmp_path / "data"
    data.mkdir()
    (data / "task.json").write_text(json.dumps(task))
    with (
        patch.object(adapter.client, "converse", return_value=response) as converse,
        patch.object(
            adapter.client, "converse_stream", return_value={"stream": stream}
        ) as converse_stream,
        patch(
            "arc_agi_benchmarking.adapters.bedrock.boto3.client",
            return_value=adapter.client,
        ),
        patch("main.utils.read_models_config", return_value=config),
        patch(
            "arc_agi_benchmarking.adapters.provider.read_models_config",
            return_value=config,
        ),
        patch("main.setup_logging"),
    ):
        main_cli(
            [
                "--config",
                config.name,
                "--data_dir",
                str(data),
                "--task_id",
                "task",
                "--num_attempts",
                "1",
                "--retry_attempts",
                "3",
                "--save_submission_dir",
                str(tmp_path / "out"),
            ]
        )
    saved = json.loads((tmp_path / "out" / "task.json").read_text())
    attempt = saved[0]["attempt_1"]
    assert attempt["answer"] == expected
    assert attempt["correct"] is bool(expected)
    assert attempt["metadata"]["usage"]["total_tokens"] == 135
    assert attempt["metadata"]["cost"]["total_cost"] == pytest.approx(0.0001595)
    assert attempt["metadata"]["choices"][1]["message"]["content"] == text
    if streaming:
        converse_stream.assert_called_once()
        converse.assert_not_called()
        stream.close.assert_called_once()
    else:
        converse.assert_called_once()
        converse_stream.assert_not_called()


def test_bedrock_config_and_preflight_use_sdk_credentials_not_keys(monkeypatch):
    config = read_models_config("amazon-ergo-1-0-bedrock")
    assert config.api_key_env is None
    assert "aws_region" not in config.kwargs
    with patch("boto3.Session") as session:
        session.return_value.get_credentials.return_value = None
        assert not validate_api_key("bedrock", aws_region=config.aws_region).passed
        session.return_value.get_credentials.return_value = object()
        assert validate_api_key("bedrock", aws_region=config.aws_region).passed
    values = config.model_dump()
    values["provider"] = "openai"
    with pytest.raises(ValueError, match="api_key_env"):
        ModelConfig.model_validate(values)
