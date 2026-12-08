"""Native Bedrock text predictions using refreshable AWS SDK credentials."""

import os
from datetime import datetime, timezone

import boto3
from botocore.config import Config

from .provider import ProviderAdapter
from arc_agi_benchmarking.errors import PermanentProviderError
from arc_agi_benchmarking.schemas import (
    Attempt,
    AttemptMetadata,
    Choice,
    CompletionTokensDetails,
    Cost,
    Message,
    PromptTokensDetails,
    Usage,
)
from arc_agi_benchmarking.utils.parsing import parse_and_validate_json


# A completed model outcome consumes an attempt, even if no usable grid was
# produced. Missing terminal events/usage and transport errors remain retryable.
_ANSWER_STOP_REASONS = {"end_turn", "stop_sequence", "max_tokens"}
_COMPLETED_STOP_REASONS = _ANSWER_STOP_REASONS | {
    "tool_use",
    "guardrail_intervened",
    "content_filtered",
    "malformed_model_output",
    "malformed_tool_use",
    "model_context_window_exceeded",
}


class BedrockAdapter(ProviderAdapter):
    def init_client(self):
        region = (
            self.model_config.aws_region
            or os.getenv("AWS_REGION")
            or os.getenv("AWS_DEFAULT_REGION")
        )
        if not region:
            raise PermanentProviderError(
                "Bedrock requires aws_region or an AWS region environment variable."
            )
        allowed = {
            "stream",
            "max_tokens",
            "temperature",
            "top_p",
            "stop_sequences",
            "additional_model_request_fields",
            "rate_limit",
        }
        unknown = self.model_config.kwargs.keys() - allowed
        if unknown:
            raise PermanentProviderError(
                f"Unsupported Bedrock options: {', '.join(sorted(unknown))}"
            )
        if not isinstance(self.model_config.kwargs.get("stream", False), bool):
            raise PermanentProviderError("Bedrock stream must be a boolean.")
        return boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(
                connect_timeout=10, read_timeout=300, retries={"total_max_attempts": 1}
            ),
        )

    def make_prediction(self, prompt, task_id=None, test_id=None, pair_index=0):
        started = datetime.now(timezone.utc)
        config = self.model_config.kwargs
        fields = {
            "max_tokens": "maxTokens",
            "temperature": "temperature",
            "top_p": "topP",
            "stop_sequences": "stopSequences",
        }
        kwargs = {
            "modelId": self.model_config.model_name,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                wire: config[key] for key, wire in fields.items() if key in config
            },
        }
        if "additional_model_request_fields" in config:
            kwargs["additionalModelRequestFields"] = config[
                "additional_model_request_fields"
            ]
        if config.get("stream", False):
            response = self._stream(kwargs)
        else:
            response = self._request("bedrock.converse", self.client.converse, **kwargs)
        data = response.get("usage", {})
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        answer = "".join(block.get("text", "") for block in blocks)
        reasoning = "".join(
            block.get("reasoningContent", {}).get("reasoningText", {}).get("text", "")
            for block in blocks
        )
        if (
            response.get("stopReason") not in _COMPLETED_STOP_REASONS
            or not {"inputTokens", "outputTokens"} <= data.keys()
        ):
            raise RuntimeError("Bedrock returned an incomplete prediction or missing usage.")
        cached = data.get("cacheReadInputTokens", 0)
        written = data.get("cacheWriteInputTokens", 0)
        inputs = data["inputTokens"] + cached + written
        outputs = data["outputTokens"]
        pricing = self.model_config.pricing
        input_cost = (
            data["inputTokens"] * pricing.input
            + cached
            * (pricing.cache_read if pricing.cache_read is not None else pricing.input)
            + written
            * (
                pricing.cache_write
                if pricing.cache_write is not None
                else pricing.input
            )
        ) / 1_000_000
        output_cost = outputs * pricing.output / 1_000_000
        return Attempt(
            # Keep partial/refusal text in metadata, but never score blocked or
            # malformed output as a prediction. Unparseable text is a failure too.
            answer=(
                self.extract_json_from_response(answer)
                if response["stopReason"] in _ANSWER_STOP_REASONS
                else []
            ),
            metadata=AttemptMetadata(
                model=self.model_config.model_name,
                provider="bedrock",
                start_timestamp=started,
                end_timestamp=datetime.now(timezone.utc),
                choices=[
                    Choice(index=0, message=Message(role="user", content=prompt)),
                    Choice(index=1, message=Message(role="assistant", content=answer)),
                ],
                reasoning_summary=reasoning or None,
                kwargs=config,
                task_id=task_id,
                test_id=test_id,
                pair_index=pair_index,
                usage=Usage(
                    prompt_tokens=inputs,
                    completion_tokens=outputs,
                    total_tokens=inputs + outputs,
                    prompt_tokens_details=PromptTokensDetails(
                        cache_read_tokens=cached, cache_creation_tokens=written
                    ),
                    completion_tokens_details=CompletionTokensDetails(
                        reasoning_tokens=0,
                        accepted_prediction_tokens=0,
                        rejected_prediction_tokens=0,
                    ),
                ),
                cost=Cost(
                    prompt_cost=input_cost,
                    completion_cost=output_cost,
                    total_cost=input_cost + output_cost,
                ),
            ),
        )

    def _stream(self, kwargs):
        source = self._request(
            "bedrock.converse_stream",
            self.client.converse_stream,
            _raw_log_deferred=True,
            **kwargs,
        )
        stream = source["stream"]
        text = []
        reasoning = []
        usage = {}
        stop = None
        try:
            for event in stream:
                if any(key.endswith("Exception") for key in event):
                    raise RuntimeError(f"Bedrock stream failed: {event}")
                delta = event.get("contentBlockDelta", {}).get("delta", {})
                text.append(delta.get("text", ""))
                reasoning.append(delta.get("reasoningContent", {}).get("text", ""))
                if "metadata" in event:
                    usage = event["metadata"].get("usage", {})
                if "messageStop" in event:
                    stop = event["messageStop"]["stopReason"]
            response = {
                "output": {
                    "message": {
                        "content": [
                            {"text": "".join(text)},
                            {
                                "reasoningContent": {
                                    "reasoningText": {"text": "".join(reasoning)}
                                }
                            },
                        ]
                    }
                },
                "usage": usage,
                "stopReason": stop,
                "ResponseMetadata": source.get("ResponseMetadata", {}),
            }
            if (
                stop not in _COMPLETED_STOP_REASONS
                or not {"inputTokens", "outputTokens"} <= usage.keys()
            ):
                raise RuntimeError(
                    "Bedrock stream ended without a complete prediction and usage."
                )
            self._record_deferred_raw_api_success(source, response)
            return response
        except Exception as error:
            self._record_deferred_raw_api_failure(source, error)
            raise
        finally:
            stream.close()

    def extract_json_from_response(self, input_response):
        try:
            return parse_and_validate_json(input_response) or []
        except ValueError:
            # A completed response with no parseable grid is a scored failure,
            # not a reason to sample another answer and discard its usage.
            return []
