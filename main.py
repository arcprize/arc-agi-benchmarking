import os
import json
from arc_agi_benchmarking.adapters import ProviderAdapter, AnthropicAdapter, OpenAIAdapter, DeepseekAdapter, GeminiAdapter, HuggingFaceFireworksAdapter, FireworksAdapter, GrokAdapter, OpenRouterAdapter, XAIAdapter, RandomAdapter, AzureAdapter, ClaudeagentsdkAdapter
from pathlib import Path
from arc_agi_benchmarking.errors import is_permanent_provider_error
from arc_agi_benchmarking.adapters import (
    BedrockAdapter,
    ProviderAdapter,
    AnthropicAdapter,
    OpenAIAdapter,
    DeepseekAdapter,
    GeminiAdapter,
    HuggingFaceFireworksAdapter,
    FireworksAdapter,
    GrokAdapter,
    OpenRouterAdapter,
    DashScopeAdapter,
    MuleRouterAdapter,
    XAIAdapter,
    RandomAdapter,
    ClaudeagentsdkAdapter,
    CodexcliAdapter,
    TogetherAdapter,
)
from dotenv import load_dotenv
import arc_agi_benchmarking.utils as utils
from arc_agi_benchmarking.utils.metrics import timeit, set_metrics_enabled
from arc_agi_benchmarking.utils.logging_utils import setup_logging
from arc_agi_benchmarking.utils.logging_utils import RawAPILogger
from arc_agi_benchmarking.schemas import ARCPair, Attempt
from arc_agi_benchmarking.prompts.prompt_manager import convert_task_pairs_to_prompt
from typing import List, Optional
import argparse
import logging
from contextlib import nullcontext

logger = logging.getLogger(__name__)

load_dotenv()

PROVIDER_ADAPTERS = {
    "bedrock": BedrockAdapter,
    "anthropic": AnthropicAdapter,
    "openai": OpenAIAdapter,
    "deepseek": DeepseekAdapter,
    "gemini": GeminiAdapter,
    "google": GeminiAdapter,
    "huggingfacefireworks": HuggingFaceFireworksAdapter,
    "fireworks": FireworksAdapter,
    "grok": GrokAdapter,
    "openrouter": OpenRouterAdapter,
    "dashscope": DashScopeAdapter,
    "mulerouter": MuleRouterAdapter,
    "xai": XAIAdapter,
    "random": RandomAdapter,
    "azure": AzureAdapter,  
    "claudeagentsdk": ClaudeagentsdkAdapter,
    "codexcli": CodexcliAdapter,
    "together": TogetherAdapter,
}


class ARCTester:
    def __init__(
        self,
        config: str,
        save_submission_dir: str,
        overwrite_submission: bool,
        print_submission: bool,
        num_attempts: int,
        retry_attempts: int,
        request_limiter=None,
        raw_api_logger: Optional[RawAPILogger] = None,
        orchestrator_attempt: int = 1,
    ):
        self.config = config
        self.model_config = utils.read_models_config(config)
        self.request_limiter = request_limiter
        self.raw_api_logger = raw_api_logger
        self.orchestrator_attempt = orchestrator_attempt
        self.provider = self.init_provider(self.model_config.provider)
        self.save_submission_dir = save_submission_dir
        self.overwrite_submission = overwrite_submission
        self.print_submission = print_submission
        self.num_attempts = num_attempts
        self.retry_attempts = retry_attempts

    def init_provider(self, provider_name: str) -> ProviderAdapter:
        try:
            adapter_cls = PROVIDER_ADAPTERS[provider_name]
        except KeyError:
            raise ValueError(f"Unsupported provider: {provider_name}")
        adapter_kwargs = {"request_limiter": self.request_limiter}
        if self.raw_api_logger is not None:
            adapter_kwargs["raw_api_logger"] = self.raw_api_logger
        return adapter_cls(self.config, **adapter_kwargs)

    def predict_task_output(
        self,
        training_pairs: List[ARCPair],
        test_input: ARCPair,
        task_id: str,
        test_id: str,
        pair_index: int,
    ):
        """
        Given a task, predict the test output. This reponse may need parsing.

        Convert the training pairs and test pairs into a prompt
        Give the prompt to the LLM
        return the response
        """

        # Convert the training pairs and test pairs into a prompt
        prompt = convert_task_pairs_to_prompt(training_pairs, test_input)

        logger.info(
            f"Making prediction for task {task_id}, test {test_id}, pair_index {pair_index}"
        )
        logger.debug(
            f"Using model config: {self.model_config.name} ({self.model_config.provider})"
        )
        logger.debug(f"Prompt length: {len(prompt)} characters")

        try:
            logger.debug("Waiting for model response...")
            response: Attempt = self.provider.make_prediction(
                prompt, task_id=task_id, test_id=test_id, pair_index=pair_index
            )

            logger.debug(
                f"Response received - Cost: ${response.metadata.cost.total_cost:.6f}, Usage: {response.metadata.usage.total_tokens} tokens"
            )

            # In verbose mode, show more detailed response info
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Response details - Model: {response.metadata.model}")
                if (
                    hasattr(response.metadata.usage, "completion_tokens_details")
                    and response.metadata.usage.completion_tokens_details
                ):
                    reasoning_tokens = response.metadata.usage.completion_tokens_details.reasoning_tokens
                    if reasoning_tokens > 0:
                        logger.debug(f"Reasoning tokens used: {reasoning_tokens}")

        except Exception as e:
            logger.error(
                f"Provider prediction failed for task {task_id}, test {test_id}, pair_index {pair_index}: {e}"
            )
            if logger.isEnabledFor(logging.DEBUG):
                import traceback

                logger.debug(f"Full traceback:\n{traceback.format_exc()}")
            raise

        return response

    def get_task_prediction(
        self,
        training_pairs: List[ARCPair],
        test_input: ARCPair,
        task_id: str,
        test_id: str,
        pair_index: int,
    ) -> Attempt:
        """
        Modified to return the full Attempt object instead of just the parsed answer
        Uses the refactored parsing logic from arc_agi_benchmarking.parsing
        """
        # Get the initial response as an Attempt object
        attempt: Attempt = self.predict_task_output(
            training_pairs, test_input, task_id, test_id, pair_index
        )

        try:
            # If the validator couldn't parse the answer, fall back to the provider extractor
            if isinstance(attempt.answer, str):
                parsed = self.provider.extract_json_from_response(attempt.answer)
                if parsed is None:
                    raise ValueError("Failed to parse answer")
                attempt.answer = parsed
            return attempt
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(
                f"Parsing/Validation failed for task {task_id}, test {test_id}, pair_index {pair_index}: {e}",
                exc_info=True,
            )
            raise

    @timeit
    def generate_task_solution(self, data_dir, task_id):
        """
        Generates and saves the solution for a specific ARC task.

        Args:
            data_dir: The directory containing the ARC task data (e.g., 'data/arc-agi/data/evaluation').
            task_id: The ID of the specific task to solve (e.g., '0a1d4ef5').

        Instance attributes used:
            self.config: The model configuration name being used.
            self.num_attempts: The number of prediction attempts per test pair.
            self.retry_attempts: The number of internal retries if a prediction attempt fails.
            self.save_submission_dir: Directory to save the final submission JSON.
            self.overwrite_submission: Whether to overwrite existing submission files.
            self.print_submission: Whether to log the final submission JSON content.
            self.provider: The initialized provider adapter.

        Returns:
            A list representing the submission structure. Existing non-null attempts are
            preserved unless overwrite is enabled. Returns None immediately if an existing
            submission already contains every expected non-null attempt.
        """

        logger.info(f"Running task {task_id} with config {self.config}")
        utils.validate_data(data_dir, task_id)

        # Use the config name as the test_id
        test_id = self.config

        logger.info(f"Using model_config: {test_id} for task_id: {task_id}")

        train_pairs = utils.get_train_pairs_from_task(data_dir, task_id)
        test_input_pairs = utils.get_test_input_from_task(data_dir, task_id)
        test_pairs = utils.get_test_pairs_from_task(data_dir, task_id)

        task_attempts = [dict() for _ in test_input_pairs]
        if (
            self.save_submission_dir
            and utils.submission_exists(self.save_submission_dir, task_id)
            and not self.overwrite_submission
        ):
            saved_submission = utils.load_submission(
                self.save_submission_dir, task_id
            )
            task_attempts = utils.normalize_submission_pairs(
                saved_submission, len(test_input_pairs)
            )
            if utils.submission_attempts_complete(
                task_attempts, self.num_attempts
            ):
                logger.info(
                    f"Submission for task {task_id} using {test_id} is complete, skipping"
                )
                return

            missing_attempt_count = sum(
                pair_attempts.get(f"attempt_{attempt_num}") is None
                for pair_attempts in task_attempts
                for attempt_num in range(1, self.num_attempts + 1)
            )
            logger.info(
                f"Submission for task {task_id} using {test_id} has "
                f"{missing_attempt_count} null or missing attempt(s); retrying them"
            )

        has_new_attempts = False

        # Go through each test pair to get a prediction. 96% of challenges have 1 pair.
        for t, pair_input_obj in enumerate(test_input_pairs):
            pair_index = t
            logger.info(
                f"Starting task {task_id}, ModelConfig: {test_id}, Test Pair Index: {pair_index + 1}/{len(test_input_pairs)}"
            )

            pair_submission_attempts = task_attempts[pair_index]

            # Run through each prediction attempt
            for attempt_num in range(1, self.num_attempts + 1):
                attempt_key = f"attempt_{attempt_num}"
                if pair_submission_attempts.get(attempt_key) is not None:
                    logger.debug(
                        f"    Task {task_id}, ModelConfig {test_id}, Pair {pair_index + 1}, "
                        f"Attempt #{attempt_num} already has a response; preserving it"
                    )
                    continue
                pair_submission_attempts[attempt_key] = None

                for retry_num in range(self.retry_attempts):
                    try:
                        logger.debug(
                            f"    Task {task_id}, ModelConfig {test_id}, Pair {pair_index + 1}, Predicting attempt #{attempt_num}, retry #{retry_num + 1}"
                        )
                        # Now storing the full attempt object with task_id and test_id
                        api_logger = getattr(self, "raw_api_logger", None)
                        request_context = nullcontext()
                        if api_logger is not None:
                            request_context = self.provider.request_context(
                                config=self.config,
                                provider=self.model_config.provider,
                                model=self.model_config.model_name,
                                task_id=task_id,
                                pair_index=pair_index,
                                attempt=attempt_num,
                                retry=retry_num + 1,
                                orchestrator_attempt=self.orchestrator_attempt,
                            )
                        with request_context:
                            attempt_obj = self.get_task_prediction(
                                training_pairs=train_pairs,
                                test_input=pair_input_obj,
                                task_id=task_id,
                                test_id=test_id,
                                pair_index=pair_index,
                            )

                        if attempt_obj is not None:
                            logger.debug(
                                f"    Task {task_id}, ModelConfig {test_id}, Pair {pair_index + 1}, Attempt #{attempt_num} successful. Prediction: {attempt_obj.answer}"
                            )
                            # Set correct field by comparing to ground truth
                            attempt_obj.correct = (
                                attempt_obj.answer == test_pairs[pair_index].output
                            )
                            pair_submission_attempts[attempt_key] = (
                                attempt_obj.model_dump(mode="json")
                            )
                            has_new_attempts = True
                            break
                    except Exception as e:
                        if is_permanent_provider_error(e):
                            # Preserve billed responses obtained before a later
                            # auth/configuration failure without creating a new
                            # all-null submission for an infrastructure outage.
                            if has_new_attempts and self.save_submission_dir:
                                utils.save_submission(
                                    self.save_submission_dir, task_id, task_attempts
                                )
                            raise
                        error_msg = f"    Task {task_id}, ModelConfig {test_id}, Pair {pair_index + 1}, Attempt #{attempt_num}, Retry #{retry_num + 1} failed. Error: {e}"
                        logger.warning(error_msg)

                        # In verbose mode, show full traceback for debugging
                        if logger.isEnabledFor(logging.DEBUG):
                            import traceback

                            logger.debug(
                                f"Full traceback for the above error:\n{traceback.format_exc()}"
                            )

                    if retry_num == self.retry_attempts - 1:
                        logger.warning(
                            f"    Task {task_id}, ModelConfig {test_id}, Pair {pair_index + 1}, All {self.retry_attempts} retries failed for attempt #{attempt_num}"
                        )

        if self.print_submission:
            # Log the submission content; use json.dumps for potentially large structures
            logger.info(
                f"Final submission for task {task_id}, ModelConfig {test_id}:\n{json.dumps(task_attempts, indent=4)}"
            )

        if self.save_submission_dir:
            # Save null slots too so scoring can count them as zero and a later run
            # can identify exactly which attempts still need a response.
            utils.save_submission(self.save_submission_dir, task_id, task_attempts)
            logger.info(
                f"Submission for task {task_id}, ModelConfig {test_id} saved to {self.save_submission_dir}"
            )

        if not utils.submission_attempts_complete(task_attempts, self.num_attempts):
            logger.warning(
                f"Task {task_id}, ModelConfig {test_id} still has null attempts after all retries."
            )

        return task_attempts


def main_cli(cli_args: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Run ARC Tester")
    parser.add_argument(
        "--data_dir", type=str, help="Data set to run. Configure in config/config.json"
    )
    parser.add_argument("--task_id", type=str, help="Specific task ID to run")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Configuration name (e.g., 'o1_high', 'gemini_short_response')",
    )
    parser.add_argument(
        "--save_submission_dir",
        type=str,
        metavar="FOLDER_NAME",
        help="Folder name to save the submissions under Ex: 'submissions/o1_high'",
    )
    parser.add_argument(
        "--overwrite_submission",
        action="store_true",
        help="Overwrite the submission if it already exists",
    )
    parser.add_argument(
        "--print_submission",
        action="store_true",
        help="Print the submission to the console after each task",
    )
    parser.add_argument(
        "--task_set",
        type=str,
        default="public_eval",
        choices=["public_eval", "public_training"],
        help="Task set to run",
    )
    parser.add_argument(
        "--num_attempts",
        type=int,
        default=2,
        help="Number of attempts for each prediction",
    )
    parser.add_argument(
        "--retry_attempts",
        type=int,
        default=2,
        help="Number of retry attempts for failed predictions",
    )
    parser.add_argument(
        "--enable-metrics",
        action="store_true",
        default=False,
        help="Enable metrics collection and dumping (disabled by default).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output (shows debug info for arc_agi_benchmarking only, keeps libraries quiet)",
    )
    args = parser.parse_args(cli_args)

    # Set metrics enabled status based on CLI arg first
    set_metrics_enabled(args.enable_metrics)

    # Prepare log file path for structured JSON logs
    log_dir = Path("logs") / args.config / args.task_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "openai.jsonl"

    # Configure structured logging (writes to console and file)
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(
        level=log_level,
        log_file=log_path,
        quiet_libraries=True,
    )

    # Enable OpenAI SDK logging to capture API calls
    logging.getLogger("openai").setLevel(logging.INFO)

    if args.verbose:
        logger.info("Verbose mode enabled - showing debug output")
    logger.info(f"Structured logs will be written to {log_path}")

    raw_api_logger = RawAPILogger()
    logger.info(
        "Raw API events will be appended to %s (run_id=%s)",
        log_path,
        raw_api_logger.run_id,
    )

    arc_solver = ARCTester(
        config=args.config,
        save_submission_dir=args.save_submission_dir,
        overwrite_submission=args.overwrite_submission,
        print_submission=args.print_submission,
        num_attempts=args.num_attempts,
        retry_attempts=args.retry_attempts,
        raw_api_logger=raw_api_logger,
    )

    arc_solver.generate_task_solution(data_dir=args.data_dir, task_id=args.task_id)
    # Optionally return the solver or a status for more detailed testing if needed
    # For this test, we'll just ensure it runs without error.


if __name__ == "__main__":
    main_cli()
