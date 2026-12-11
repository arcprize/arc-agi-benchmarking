"""Offline checks for choosing a model before running the batch benchmark."""

import json
import os
from pathlib import Path
import subprocess
import sys

import httpx
from openai import OpenAI
import pytest

from arc_agi_benchmarking.adapters.open_ai import OpenAIAdapter
from arc_agi_benchmarking.utils.task_utils import read_models_config


RUN_ALL = Path(__file__).resolve().parents[3] / "cli" / "run_all.py"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ([], "the following arguments are required: --config"),
        (["--config", "  "], "--config must be a non-empty model configuration name"),
    ],
)
def test_batch_requires_an_explicit_config(tmp_path, args, error):
    result = subprocess.run(
        [sys.executable, str(RUN_ALL), *args],
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path),
            "PYTHON_DOTENV_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert error in result.stderr
    assert not (tmp_path / "submissions").exists()


def test_luna_config_uses_native_responses_and_no_reasoning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture")
    calls = []

    def handle(request):
        assert request.method == "POST"
        assert str(request.url) == "https://api.openai.com/v1/responses"
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "resp_offline",
            "object": "response",
            "created_at": 0,
            "model": "gpt-6-luna",
            "status": "completed",
            "output": [{
                "id": "msg_offline",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "[[1]]", "annotations": []}],
            }],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        })

    with OpenAI(
        api_key="offline-fixture",
        base_url="https://api.openai.com/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    ) as client:
        monkeypatch.setattr("arc_agi_benchmarking.adapters.open_ai.OpenAI", lambda **_: client)
        adapter = OpenAIAdapter("gpt-6-luna-thinking-none")
        assert adapter.make_prediction("Return a one-cell grid.").answer == [[1]]

    assert calls == [{
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": "Return a one-cell grid."}],
        "reasoning": {"effort": "none"},
        "max_output_tokens": 8000,
    }]


def test_historical_config_still_selects_the_old_snapshot():
    config = read_models_config("gpt-4o-2024-11-20")
    assert config.model_name == "gpt-4o-2024-11-20"
