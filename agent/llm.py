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
import json
import os
import random
import time
from collections import deque
from types import SimpleNamespace
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

_PREFIXES = ("openai/", "hosted_vllm/", "nvidia_nim/", "ollama/")


class _RateLimiter:
    """Sliding-window limiter shared by every agent instance in this process.

    Adaptive: a 429 lowers the allowed rate for everyone (x0.9, floor 6/min) and each success raises
    it by 1/min back to the configured cap, so many agents back off together instead of hammering a
    busy endpoint, without settling far below what the endpoint actually allows.
    """

    def __init__(self, rpm: int):
        self.cap = float(rpm)
        self.rpm = float(rpm)
        self.calls: deque[float] = deque()
        self.lock = asyncio.Lock()

    def throttled(self) -> None:
        self.rpm = max(min(6.0, self.cap), self.rpm * 0.9)

    def succeeded(self) -> None:
        self.rpm = min(self.cap, self.rpm + 1.0)

    async def wait(self, deadline: float | None = None) -> None:
        if self.cap <= 0:
            return
        while True:
            async with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < int(self.rpm) or (deadline is not None and now > deadline):
                    self.calls.append(now)
                    return
                sleep_for = 60 - (now - self.calls[0]) + 0.05
                if deadline is not None:
                    sleep_for = max(0.05, min(sleep_for, deadline - now))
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


def _est_tokens(obj) -> int:
    """Rough token estimate (~3.5 characters per token), used only when the server sends no usage."""
    try:
        return int(len(json.dumps(obj, default=str)) / 3.5)
    except Exception:  # noqa: BLE001
        return 0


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
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "32768"))

    async def chat(self, messages: list[dict], tools: list[dict], deadline: float | None = None,
                   medium_effort: bool = False, logger=None):
        """Returns (message, usage_dict, finish_reason). Retries transient errors until the deadline.

        medium_effort uses the model's documented "on (medium)" reasoning level
        (chat_template_kwargs enable_thinking + medium_effort), which thinks less per turn.
        """
        attempt = 0
        kwargs = {"enable_thinking": True}
        if medium_effort:
            kwargs["medium_effort"] = True
        while True:
            await _limiter().wait(deadline)
            try:
                result = await self._stream(messages, tools, kwargs, deadline)
                _limiter().succeeded()
                return result
            except Exception as e:  # noqa: BLE001
                attempt += 1
                status = getattr(e, "status_code", None)
                if status == 429:
                    _limiter().throttled()
                msg = str(e)
                # 422 = the provider's input screen rejected the request: retrying the same input
                # cannot help, so let the caller change it.
                if status == 422:
                    raise
                # A request that is too long will not succeed on retry: let the caller shrink it.
                if status == 400 and ("context" in msg.lower() or "length" in msg.lower() or "token" in msg.lower()):
                    raise
                if (attempt > 30 and status != 429) or attempt > 400 or (deadline is not None and time.monotonic() > deadline):
                    raise
                if status == 429:
                    # The free endpoint rejects a share of requests when it is busy; a rejected
                    # request costs nothing, so retry soon instead of backing off for minutes.
                    wait = min(12.0, 2.0 * (1.3 ** min(attempt, 10))) + random.random() * 3
                else:
                    wait = min(60.0, 2.0 * (1.6 ** min(attempt, 8))) + random.random() * 2
                if logger is not None:
                    if status != 429 or attempt % 10 == 1:
                        logger.warning("LLM retry %d after %s: %s", attempt, status, msg[:200])
                if deadline is not None:
                    wait = min(wait, max(0.0, deadline - time.monotonic()))
                await asyncio.sleep(wait)

    async def _stream(self, messages, tools, kwargs, deadline):
        """Streamed request: keeps long generations alive and lets us stop a turn that runs too long.

        Returns (message, usage, finish_reason). finish_reason is "length" when the model hit
        max_tokens or the per-call time cap before acting.
        """
        call_cap = float(os.environ.get("LLM_CALL_CAP_SEC", "420"))
        t_end = time.monotonic() + call_cap
        if deadline is not None:
            t_end = min(t_end, deadline)
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"chat_template_kwargs": kwargs},
        )
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict] = {}
        finish = None
        usage: dict = {}
        cut = False
        try:
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = {"prompt_tokens": chunk.usage.prompt_tokens or 0,
                             "completion_tokens": chunk.usage.completion_tokens or 0}
                if chunk.choices:
                    ch = chunk.choices[0]
                    d = ch.delta
                    if d is not None:
                        if d.content:
                            content.append(d.content)
                        rc = getattr(d, "reasoning_content", None) or (getattr(d, "model_extra", None) or {}).get("reasoning_content")
                        if rc:
                            reasoning.append(rc)
                        for tc in d.tool_calls or []:
                            slot = calls.setdefault(tc.index or 0, {"id": None, "name": "", "args": ""})
                            if tc.id:
                                slot["id"] = tc.id
                            if tc.function is not None:
                                if tc.function.name:
                                    slot["name"] = tc.function.name
                                if tc.function.arguments:
                                    slot["args"] += tc.function.arguments
                    if ch.finish_reason:
                        finish = ch.finish_reason
                if time.monotonic() > t_end and finish is None:
                    cut = True
                    break
        finally:
            try:
                await stream.close()
            except Exception:  # noqa: BLE001
                pass
        text = "".join(content)
        rtext = "".join(reasoning)
        if cut:
            finish = "length"
            calls = {}
        if not usage:
            usage = {"prompt_tokens": _est_tokens(messages) + _est_tokens(tools),
                     "completion_tokens": int((len(text) + len(rtext) + sum(len(c["args"]) for c in calls.values())) / 3.5)}
        if finish is None and not calls and not text:
            raise RuntimeError("stream ended without a finish reason")
        tool_calls = [
            SimpleNamespace(id=c["id"] or f"call_{i}_{int(time.time() * 1000)}", function=SimpleNamespace(name=c["name"], arguments=c["args"] or "{}"))
            for i, c in sorted(calls.items())
            if c["name"]
        ]
        msg = SimpleNamespace(content=text or None, reasoning_content=rtext or None, tool_calls=tool_calls or None, model_extra={})
        return msg, usage, finish
