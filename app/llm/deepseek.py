from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.logging import get_logger

log = get_logger(__name__)
RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


class DeepSeekError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"DeepSeek HTTP {status}: {message}")
        self.status = status
        self.message = message


@dataclass(slots=True)
class DeepSeekResult:
    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0


class DeepSeekClient:
    """Minimal async client for the DeepSeek Chat Completions API (eval judge)."""

    def __init__(
        self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.settings = settings
        self._transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.settings.deepseek_api_key)

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        max_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> DeepSeekResult:
        if not self.configured:
            raise DeepSeekError(0, "DEEPSEEK_API_KEY is not configured")
        model = model or self.settings.deepseek_model
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self.settings.deepseek_api_key}"}
        async with httpx.AsyncClient(
            timeout=self.settings.deepseek_timeout_sec, transport=self._transport
        ) as client:
            response: httpx.Response | None = None
            for attempt in range(1, 3):
                response = await client.post(
                    f"{self.settings.deepseek_base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if response.status_code == 200:
                    break
                if response.status_code in RETRYABLE and attempt < 2:
                    log.warning("deepseek_retry", status=response.status_code)
                    await asyncio.sleep(1)
                    continue
                raise DeepSeekError(response.status_code, response.text[:300])
        if response is None or response.status_code != 200:
            raise DeepSeekError(0, "no response from DeepSeek")
        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise DeepSeekError(200, f"unexpected response: {str(exc)[:200]}") from exc
        usage = data.get("usage") or {}
        return DeepSeekResult(
            content=str(content),
            model=str(data.get("model") or model),
            tokens_in=int(usage.get("prompt_tokens", 0)),
            tokens_out=int(usage.get("completion_tokens", 0)),
        )
