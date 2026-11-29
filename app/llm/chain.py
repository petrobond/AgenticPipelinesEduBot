from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.llm.gigachat import ChatResult, GigaChatClient, GigaChatError
from app.logging import get_logger

log = get_logger(__name__)
RETRYABLE = {402, 413, 429, 500, 502, 503, 504}


class LLMUnavailable(RuntimeError):
    """All GigaChat models failed."""


@dataclass(slots=True)
class LLMResult:
    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0


class LLMChain:
    """GigaChat Ultra -> Pro -> Lite fallback (adapted from gostrag/app/llm/chain.py)."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.client = GigaChatClient(settings, transport=transport)
        models = [
            settings.gigachat_model_ultra,
            settings.gigachat_model_pro,
            settings.gigachat_model_lite,
        ]
        self.models = list(dict.fromkeys(model for model in models if model))

    @property
    def configured(self) -> bool:
        return self.client.configured

    async def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1600,
        temperature: float = 0.2,
    ) -> LLMResult:
        if not self.configured:
            raise LLMUnavailable("GIGACHAT_CREDENTIALS is not configured")
        errors: list[str] = []
        for model in self.models:
            for attempt in range(1, self.settings.llm_max_attempts + 1):
                try:
                    result: ChatResult = await self.client.chat(
                        model, messages, temperature=temperature, max_tokens=max_tokens
                    )
                    return LLMResult(
                        content=result.content,
                        model=result.model,
                        tokens_in=result.tokens_in,
                        tokens_out=result.tokens_out,
                    )
                except GigaChatError as exc:
                    errors.append(f"{model}: HTTP {exc.status}")
                    log.warning("llm_error", model=model, status=exc.status)
                    if exc.status in RETRYABLE and attempt < self.settings.llm_max_attempts:
                        await asyncio.sleep(min(2**attempt, 8))
                        continue
                    break
                except httpx.HTTPError as exc:
                    errors.append(f"{model}: {exc}")
                    if attempt < self.settings.llm_max_attempts:
                        await asyncio.sleep(min(2**attempt, 8))
                        continue
                    break
        raise LLMUnavailable("; ".join(errors) or "no models configured")
