"""OpenAI-compatible chat client with tool calling, retries and a shared rate limiter.

Config (environment variables, optionally from a .env file next to the repo root):
  LLM_BASE_URL   default https://integrate.api.nvidia.com/v1 (NVIDIA API catalog)
  LLM_MODEL      default nvidia/nemotron-3.5-super-vl-120b-a12b
                 (= nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 on the catalog)
  LLM_API_KEY    falls back to NVIDIA_API_KEY
  LLM_RPM        client-side request cap per minute, shared by all tasks in one process (default 36)
  LLM_TEMPERATURE / LLM_TOP_P / LLM_MAX_TOKENS
"""

import asyncio
import os
import random
import time
from collections import deque
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

_PREFIXES = ("openai/", "hosted_vllm/", "nvidia_nim/", "ollama/")


class _RateLimiter:
    """Sliding-window limiter shared by every agent instance in this process."""

    def __init__(self, rpm: int):
        self.rpm = rpm
        self.calls: deque[float] = deque()
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if self.rpm <= 0:
            return
        while True:
            async with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    return
                sleep_for = 60 - (now - self.calls[0]) + 0.05
            await asyncio.sleep(sleep_for)


_LIMITER: _RateLimiter | None = None


def _limiter() -> _RateLimiter:
    global _LIMITER
    if _LIMITER is None:
        _LIMITER = _RateLimiter(int(os.environ.get("LLM_RPM", "36")))
    return _LIMITER


def resolve_model(model_name: str | None) -> str:
    model = os.environ.get("LLM_MODEL") or model_name or DEFAULT_MODEL
    for p in _PREFIXES:
        if model.startswith(p):
            model = model[len(p):]
    return model


class LLMClient:
    def __init__(self, model_name: str | None = None):
        self.model = resolve_model(model_name)
        api_key = os.environ.get("LLM_API_KEY") or os.environ.get("NVIDIA_API_KEY") or "none"
        self.client = AsyncOpenAI(
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            api_key=api_key,
            timeout=float(os.environ.get("LLM_REQUEST_TIMEOUT", "600")),
            max_retries=0,
        )
        self.temperature = float(os.environ.get("LLM_TEMPERATURE", "1.0"))
        self.top_p = float(os.environ.get("LLM_TOP_P", "0.95"))
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "16384"))

    async def chat(self, messages: list[dict], tools: list[dict], deadline: float | None = None):
        """Returns (message, usage_dict). Retries transient errors until the deadline."""
        attempt = 0
        while True:
            await _limiter().wait()
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                )
                if not resp.choices:
                    raise RuntimeError("empty choices")
                usage = {}
                if resp.usage is not None:
                    usage = {
                        "prompt_tokens": resp.usage.prompt_tokens or 0,
                        "completion_tokens": resp.usage.completion_tokens or 0,
                    }
                return resp.choices[0].message, usage
            except Exception as e:  # noqa: BLE001
                attempt += 1
                status = getattr(e, "status_code", None)
                msg = str(e)
                # A request that is too long will not succeed on retry: let the caller shrink it.
                if status == 400 and ("context" in msg.lower() or "length" in msg.lower() or "token" in msg.lower()):
                    raise
                if attempt > 30 or (deadline is not None and time.monotonic() > deadline):
                    raise
                wait = min(60.0, 2.0 * (1.6 ** min(attempt, 8))) + random.random() * 2
                await asyncio.sleep(wait)
