from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.config import Settings
from app.llm.deepseek import DeepSeekClient, DeepSeekError
from eval.judge import _parse_json, aggregate, build_judge_prompt, judge_row, load_env_file


def test_parse_json_valid_and_markdown() -> None:
    score = _parse_json('{"verdict":"pass","coverage":0.8,"faithfulness":1}')
    assert score["verdict"] == "pass"
    assert score["coverage"] == 0.8
    assert score["missing_aspects"] == []
    fenced = _parse_json('```json\n{"verdict":"partial","coverage":0.5}\n```')
    assert fenced["verdict"] == "partial"


def test_parse_json_recovers_malformed() -> None:
    score = _parse_json('{"verdict":"pass":"","coverage":0.9}')
    assert score["verdict"] == "pass"
    assert score["coverage"] == 0.9


def test_build_prompt_contains_must_cover_and_context() -> None:
    row = {
        "answer_full": "Ответ [arXiv:2605.07161 p.3]",
        "refused": False,
        "citations": ["arXiv:2605.07161 p.3"],
        "context": [
            {
                "doc_id": "2605.07161",
                "page": 3,
                "title": "SREGym",
                "section": "Oracles",
                "text": "diagnosis and mitigation oracles",
            }
        ],
    }
    item = {
        "question": "Что за метод оракула?",
        "category": "broad_oracle",
        "must_cover": ["expected solution", "test oracle"],
        "expected_answer": "Несколько смыслов.",
        "expected_sources": ["arXiv:2605.07161 p.3"],
    }
    prompt = build_judge_prompt(row, item)
    assert "Что за метод оракула?" in prompt
    assert "expected solution" in prompt
    assert "Несколько смыслов." in prompt
    assert "arXiv:2605.07161 p.3" in prompt


def test_aggregate() -> None:
    results = [
        {"category": "broad_oracle", "judge": {"verdict": "pass", "coverage": 1.0,
                                                "faithfulness": 1.0, "citation": 1.0}},
        {"category": "broad_oracle", "judge": {"verdict": "pass", "coverage": 0.8,
                                                "faithfulness": 0.9, "citation": None}},
        {"category": "broad_verification", "judge": {"verdict": "fail", "coverage": 0.2,
                                                      "faithfulness": 0.3, "citation": 0.5}},
    ]
    payload = aggregate(results, total=3)
    assert payload["questions_total"] == 3
    assert payload["questions_scored"] == 3
    assert payload["pass_rate"] == 0.6667
    assert payload["metrics"]["coverage"] == 0.6667
    assert payload["metrics"]["citation"] == 0.75
    assert payload["by_category"]["broad_oracle"]["pass_rate"] == 1.0


def test_load_env_file_only_deepseek(tmp_path: Path, monkeypatch) -> None:
    isolated = os.environ.copy()
    isolated.pop("DEEPSEEK_API_KEY", None)
    isolated.pop("DEEPSEEK_BASE_URL", None)
    isolated.pop("TELEGRAM_BOT_TOKEN", None)
    monkeypatch.setattr(os, "environ", isolated)
    path = tmp_path / "secrets.txt"
    path.write_text(
        "# test\nDEEPSEEK_API_KEY=test-key\nDEEPSEEK_BASE_URL=https://example.test\n"
        "TELEGRAM_BOT_TOKEN=nope\n",
        encoding="utf-8",
    )
    load_env_file(path)
    assert os.environ["DEEPSEEK_API_KEY"] == "test-key"
    assert os.environ["DEEPSEEK_BASE_URL"] == "https://example.test"
    assert "TELEGRAM_BOT_TOKEN" not in os.environ


@pytest.mark.asyncio
async def test_deepseek_client_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        assert payload["model"] == "deepseek-flash"
        return httpx.Response(
            200,
            json={
                "model": "deepseek-flash",
                "choices": [{"message": {"content": '{"verdict":"pass"}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    settings = Settings(_env_file=None, deepseek_api_key="test-key")
    client = DeepSeekClient(settings, transport=httpx.MockTransport(handler))
    result = await client.chat([{"role": "user", "content": "judge"}])
    assert result.content == '{"verdict":"pass"}'
    assert result.tokens_in == 3
    assert result.tokens_out == 2


@pytest.mark.asyncio
async def test_deepseek_client_missing_key() -> None:
    client = DeepSeekClient(Settings(_env_file=None, deepseek_api_key=""))
    with pytest.raises(DeepSeekError):
        await client.chat([{"role": "user", "content": "judge"}])


@pytest.mark.asyncio
async def test_judge_row_retries_malformed_once() -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages, model=None, max_tokens=1200, temperature=0.0):
            self.calls += 1
            content = "not json" if self.calls == 1 else '{"verdict":"pass","coverage":0.9}'
            return SimpleNamespace(content=content, model="fake", tokens_in=1, tokens_out=1)

    client = FakeClient()
    row = {"answer": "answer", "answer_full": "answer", "context": []}
    item = {"question": "q", "category": "broad", "must_cover": ["x"]}
    result = await judge_row(client, row, item, model="fake", max_tokens=10)
    assert client.calls == 2
    assert result["judge"]["verdict"] == "pass"
