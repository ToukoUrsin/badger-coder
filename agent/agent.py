"""Badger: a tool-calling agent for Terminal-Bench 2.1 that runs on one open-weight model.

Loop: system prompt + task -> model picks a tool (bash, write_file, view_image, finish) ->
tool runs inside the task container via environment.exec() -> result goes back -> repeat.

What it adds to a plain ReAct loop (each is generic; nothing is task-specific):
  * native tool calling instead of parsing markdown code blocks;
  * a first observation of the machine (pwd, files, OS, tools) so the model starts informed;
  * per-command timeouts with a persistent working directory, and safe file writes (base64, chunked);
  * view_image, because the model is a vision-language model and some tasks hand it images;
  * the task's own time limit is read and shown to the model, with a warning at 75% of it;
  * a finish gate: the first "finish" triggers one forced re-verification pass;
  * context compaction: old tool outputs are cut once the prompt grows large.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import time
import tomllib
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from agent.llm import LLMClient
from agent.prompts import FINISH_CHECK, NUDGE, SYSTEM_PROMPT, TIME_WARNING, TRUNCATED

MAX_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "400"))
DEFAULT_CMD_TIMEOUT = 180
MAX_CMD_TIMEOUT = 1800
OUT_HEAD = 4000
OUT_TAIL = 6000
COMPACT_AT_TOKENS = int(os.environ.get("AGENT_COMPACT_AT_TOKENS", "100000"))
KEEP_RECENT = 12
REASONING_KEEP = 6000  # characters of cut-off thinking carried into the next turn
CHUNK = 60000  # bytes of base64 per exec call (a single argv string is capped at 128 KiB)

CWD_FILE = "/tmp/.badger_cwd"
CMD_FILE = "/tmp/.badger_cmd.sh"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash script in the task container and return its combined stdout/stderr and exit code. The working directory persists between calls; environment variables do not.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash commands to run."},
                    "timeout": {"type": "integer", "description": f"Seconds before the command is killed (default {DEFAULT_CMD_TIMEOUT}, max {MAX_CMD_TIMEOUT})."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with exactly the given content (parent directories are created).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute path, or relative to the current working directory."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Look at an image file in the container (png, jpg, gif, bmp, webp).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call only when the task is completely done and verified.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def _fmt_secs(s: float) -> str:
    s = max(0, int(s))
    return f"{s // 60} min {s % 60:02d} s" if s >= 60 else f"{s} s"


def _truncate(text: str) -> str:
    if len(text) <= OUT_HEAD + OUT_TAIL + 200:
        return text
    cut = len(text) - OUT_HEAD - OUT_TAIL
    return text[:OUT_HEAD] + f"\n\n[... {cut} characters cut; use head/tail/grep to see them ...]\n\n" + text[-OUT_TAIL:]


class BadgerAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "badger"

    def version(self) -> str | None:
        return "2.3.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    # ---------- helpers ----------
    def _time_budget(self) -> float:
        """The task's agent time limit, optionally capped by AGENT_MAX_BUDGET_SEC (the agent may stop early)."""
        t = self._task_time_limit()
        cap = os.environ.get("AGENT_MAX_BUDGET_SEC")
        return min(t, float(cap)) if cap else t

    def _task_time_limit(self) -> float:
        """The task's agent time limit in seconds (read from the trial config / task.toml)."""
        env = os.environ.get("AGENT_TIME_BUDGET_SEC")
        if env:
            return float(env)
        try:  # the Trial object that owns this agent knows the effective limit
            import gc

            from harbor.trial.trial import Trial

            for obj in gc.get_objects():
                if isinstance(obj, Trial) and (getattr(obj, "agent", None) is self or getattr(obj, "user_agent", None) is self):
                    t = getattr(obj, "_agent_timeout_sec", None)
                    if t:
                        return float(t)
        except Exception:  # noqa: BLE001
            pass
        try:
            cfg = json.loads((Path(self.logs_dir).parent / "config.json").read_text())
            agent_cfg = cfg.get("agent") or {}
            if agent_cfg.get("override_timeout_sec"):
                return float(agent_cfg["override_timeout_sec"])
            task_path = (cfg.get("task") or {}).get("path")
            if task_path:
                toml = tomllib.loads((Path(task_path) / "task.toml").read_text())
                t = (toml.get("agent") or {}).get("timeout_sec")
                if t:
                    return float(t) * float(cfg.get("agent_timeout_multiplier") or 1.0)
        except Exception:  # noqa: BLE001
            pass
        return 900.0

    async def _write_bytes(self, env: BaseEnvironment, path: str, data: bytes) -> str | None:
        b64 = base64.b64encode(data).decode()
        q = shlex.quote(path)
        tmp = shlex.quote(path + ".badger_b64")
        parent = os.path.dirname(path)
        prefix = f"mkdir -p {shlex.quote(parent)} && " if parent else ""
        r = await env.exec(command=f"{prefix}: > {tmp}", timeout_sec=60)
        if r.return_code != 0:
            return (r.stdout or "") + (r.stderr or "")
        for i in range(0, len(b64), CHUNK):
            r = await env.exec(command=f"printf %s {b64[i:i + CHUNK]} >> {tmp}", timeout_sec=60)
            if r.return_code != 0:
                return (r.stdout or "") + (r.stderr or "")
        r = await env.exec(command=f"base64 -d {tmp} > {q} && rm -f {tmp}", timeout_sec=60)
        if r.return_code != 0:
            return (r.stdout or "") + (r.stderr or "")
        return None

    async def _bash(self, env: BaseEnvironment, command: str, timeout: int) -> str:
        script = (
            f'cd "$(cat {CWD_FILE} 2>/dev/null || pwd)" 2>/dev/null\n'
            f"{command}\n"
            "__badger_rc=$?\n"
            f"pwd > {CWD_FILE} 2>/dev/null\n"
            "exit $__badger_rc\n"
        )
        err = await self._write_bytes(env, CMD_FILE, script.encode())
        if err is not None:
            return f"[could not stage command: {err.strip()[:500]}]"
        t0 = time.monotonic()
        try:
            r = await env.exec(
                command=f"timeout -k 5 {timeout} bash {CMD_FILE} < /dev/null 2>&1",
                timeout_sec=timeout + 15,
            )
        except Exception as e:  # noqa: BLE001
            return f"[command did not return within {timeout} s or failed to run: {type(e).__name__}: {str(e)[:300]}]"
        out = (r.stdout or "") + (r.stderr or "")
        note = ""
        if r.return_code == 124 and time.monotonic() - t0 >= timeout - 1:
            note = f"\n[killed: command exceeded its {timeout} s timeout; run long jobs in the background]"
        return f"{_truncate(out)}{note}\n[exit code {r.return_code}]"

    async def _view_image(self, env: BaseEnvironment, path: str) -> tuple[str, str | None]:
        q = shlex.quote(path)
        r = await env.exec(command=f"test -f {q} && wc -c < {q} && file -b --mime-type {q} 2>/dev/null || true", timeout_sec=30)
        lines = (r.stdout or "").split()
        if not lines:
            return f"[no such file: {path}]", None
        size = int(lines[0]) if lines[0].isdigit() else 0
        mime = lines[1] if len(lines) > 1 else ""
        if size > 4_000_000:
            return f"[image is {size} bytes; make a smaller copy (e.g. with python PIL) and view that]", None
        ext = path.lower().rsplit(".", 1)[-1]
        if not mime.startswith("image/"):
            mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp"}.get(ext, "image/png")
        r = await env.exec(command=f"base64 -w0 {q}", timeout_sec=60)
        if r.return_code != 0 or not r.stdout:
            return f"[could not read image: {(r.stderr or '')[:300]}]", None
        return f"Image {path} ({size} bytes) is attached in the next message.", f"data:{mime};base64,{r.stdout.strip()}"

    def _compact(self, messages: list[dict], aggressive: bool = False) -> None:
        keep = 4 if aggressive else KEEP_RECENT
        limit = len(messages) - keep
        for m in messages[2:limit]:
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 400:
                m["content"] = m["content"][:200] + "\n[... older output removed to save context ...]"
            elif m.get("role") == "user" and isinstance(m.get("content"), list):
                m["content"] = "[an image was shown here earlier]"
            elif aggressive and m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    a = tc["function"].get("arguments") or ""
                    if len(a) > 1500:
                        tc["function"]["arguments"] = json.dumps({"note": "long arguments removed to save context", "start": a[:600]})

    async def _chat_recovering(self, llm: LLMClient, messages: list[dict], deadline: float, medium: bool):
        """One model call. Recovers from requests the endpoint refuses instead of retrying them blindly:
        400 (too long, or a bad image) -> compact and drop images; 422 (the provider's input screen
        rejected an image or a piece of text) -> drop images, then withhold the newest outputs one by one."""
        withheld = 0
        for _ in range(6):
            try:
                return await llm.chat(messages, TOOLS, deadline=deadline, medium_effort=medium, logger=self.logger)
            except Exception as e:  # noqa: BLE001
                status = getattr(e, "status_code", None)
                text = str(e).lower()
                self.logger.warning("LLM call refused (%s): %s", status, str(e)[:200])
                if time.monotonic() > deadline:
                    return None
                images = [m for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)]
                if status == 400:
                    self._compact(messages, aggressive=True)
                    for m in images:
                        m["content"] = "[image could not be sent to the model]"
                elif status == 422 and images and ("media" in text or "image" in text or withheld == 0):
                    for m in images:
                        m["content"] = "[image withheld: the model provider could not screen it; inspect it with other tools]"
                elif status == 422:
                    # withhold the newest not-yet-withheld output (never the task itself)
                    for m in reversed(messages[2:]):
                        if m.get("role") in ("tool", "user") and not str(m.get("content", "")).startswith("[withheld"):
                            m["content"] = ("[withheld: the model provider's input filter rejected this output. "
                                            "If you need it, look at it again in smaller or filtered pieces.]")
                            withheld += 1
                            break
                    else:
                        return None
                else:
                    return None
        return None

    # ---------- main loop ----------
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        start = time.monotonic()
        budget = self._time_budget()
        deadline = start + budget - 10
        llm = LLMClient(model_name=self.model_name)
        self.logger.info("badger %s: model=%s time_budget=%.0fs", self.version(), llm.model, budget)

        probe = await self._bash(
            environment,
            "pwd; echo; ls -la | head -50; echo; (cat /etc/os-release 2>/dev/null | head -2); uname -m; "
            "echo; for t in python3 pip3 gcc g++ make cmake node npm cargo go java git curl wget apt-get; do "
            "p=$(command -v $t 2>/dev/null) && echo \"$t: $p\"; done; python3 --version 2>&1",
            60,
        )
        first_user = (
            f"Task:\n{instruction}\n\n"
            f"You have about {_fmt_secs(budget)} in total for this task. It runs in an isolated, disposable "
            "container set up for a command-line benchmark; everything in it is test material you may work on.\n\n"
            f"Initial look at the machine (already run for you):\n{probe}"
        )
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": first_user},
        ]
        n_in = n_out = 0
        turns = 0
        finish_requests = 0
        warned = False
        last_prompt = 0
        no_tool_streak = 0
        next_medium = False
        truncated_turns = 0
        log_path = Path(self.logs_dir) / "badger_trajectory.json"

        def record(done: bool = False) -> None:
            context.n_input_tokens = n_in
            context.n_output_tokens = n_out
            context.metadata = {"turns": turns, "finished": done, "model": llm.model, "time_budget_sec": budget,
                                "elapsed_sec": round(time.monotonic() - start, 1), "truncated_turns": truncated_turns}
            try:
                log_path.write_text(json.dumps(messages, indent=1, default=str)[:20_000_000])
            except Exception:  # noqa: BLE001
                pass

        while turns < MAX_TURNS and time.monotonic() < deadline:
            turns += 1
            if last_prompt > COMPACT_AT_TOKENS:
                self._compact(messages)
            if not warned and time.monotonic() - start > 0.75 * budget:
                warned = True
                messages.append({"role": "user", "content": TIME_WARNING.format(left=_fmt_secs(deadline - time.monotonic()))})
            use_medium = next_medium
            next_medium = False
            result = await self._chat_recovering(llm, messages, deadline, use_medium)
            if result is None:
                break
            msg, usage, finish_reason = result
            n_in += usage.get("prompt_tokens", 0)
            n_out += usage.get("completion_tokens", 0)
            last_prompt = usage.get("prompt_tokens", 0)

            tool_calls = list(msg.tool_calls or [])
            assistant = {"role": "assistant", "content": msg.content or ""}
            if tool_calls:
                assistant["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                    for tc in tool_calls
                ]
            messages.append(assistant)

            if not tool_calls:
                no_tool_streak += 1
                if finish_reason == "length":
                    # The model spent its whole output budget thinking. Keep the tail of that
                    # thinking so the work is not lost, and ask for an action at medium effort.
                    reasoning = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning_content") or ""
                    truncated_turns += 1
                    if reasoning:
                        assistant["content"] = (assistant["content"] + "\n" if assistant["content"] else "") + \
                            "[my notes so far, cut off by the length limit]\n..." + reasoning[-REASONING_KEEP:]
                    messages.append({"role": "user", "content": TRUNCATED})
                    next_medium = True
                else:
                    messages.append({"role": "user", "content": NUDGE})
                record()
                if no_tool_streak >= 6:
                    break
                continue
            no_tool_streak = 0

            done = False
            pending_images: list[tuple[str, str]] = []
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                except Exception as e:  # noqa: BLE001
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": f"[invalid JSON arguments: {e}]"})
                    continue
                if name == "bash":
                    cmd = str(args.get("command", ""))
                    try:
                        t = int(args.get("timeout") or DEFAULT_CMD_TIMEOUT)
                    except (TypeError, ValueError):
                        t = DEFAULT_CMD_TIMEOUT
                    left = int(deadline - time.monotonic()) - 5
                    if left < 5:
                        out = "[no time left to run this command]"
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
                        continue
                    t = max(5, min(t, MAX_CMD_TIMEOUT, left))
                    self.logger.info("turn %d bash: %s", turns, cmd[:200])
                    out = await self._bash(environment, cmd, t) if cmd.strip() else "[empty command]"
                elif name == "write_file":
                    path = str(args.get("path", ""))
                    content = args.get("content", "")
                    if not isinstance(content, str):
                        content = json.dumps(content)
                    if not path:
                        out = "[path is required]"
                    else:
                        if not path.startswith("/"):
                            r = await environment.exec(command=f"cat {CWD_FILE} 2>/dev/null || pwd", timeout_sec=30)
                            base = (r.stdout or "/").strip().splitlines()[-1] if (r.stdout or "").strip() else "/"
                            path = os.path.join(base, path)
                        err = await self._write_bytes(environment, path, content.encode())
                        out = f"[write failed: {err.strip()[:500]}]" if err else f"Wrote {len(content.encode())} bytes to {path}"
                elif name == "view_image":
                    out, data_url = await self._view_image(environment, str(args.get("path", "")))
                    if data_url:
                        pending_images.append((str(args.get("path", "")), data_url))
                elif name == "finish":
                    finish_requests += 1
                    if finish_requests >= 2 or time.monotonic() - start > 0.9 * budget:
                        out = "Finished."
                        done = True
                    else:
                        out = FINISH_CHECK
                else:
                    out = f"[unknown tool {name}; use bash, write_file, view_image or finish]"
                if not done:
                    out = f"{out}\n[time left: {_fmt_secs(deadline - time.monotonic())}]"
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
            for p, url in pending_images:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": f"Image {p}:"},
                    {"type": "image_url", "image_url": {"url": url}},
                ]})
            record(done)
            if done:
                break
        record(finish_requests > 0)
