# Badger: one plain tool-calling loop on Nemotron 3.5 Super (NVFP4)

**Subtitle:** A small Harbor agent for Terminal-Bench 2.1 on an open 120B-A12B hybrid model, run on a free hosted endpoint

| field | value |
|---|---|
| code_url | https://github.com/ToukoUrsin/badger-coder/tree/v1.0-submission |
| scaffold | own Harbor BaseAgent (badger 2.3.1): one native tool-calling loop, finish gate, time awareness, context compaction |
| model | nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 |
| quantization | NVFP4 (NVIDIA's published mixed-precision checkpoint: 4-bit FP weights for most layers, 8-bit or BF16 for the rest; nothing below 4-bit) |
| reported_vram | 77.1 GB |
| tb_score | 0.44944 |
| total_tokens | 38492736 |
| leaderboard_score | 0.44939 |
| gpu | hosted: NVIDIA API catalog endpoint nvidia/nemotron-3.5-super-vl-120b-a12b (free tier; NVIDIA's hardware, not disclosed) |
| mean_wallclock_per_task | 18m 10s |

## 1. Summary

Badger is a small Harbor agent for Terminal-Bench 2.1 (about 700 lines; the loop in `agent/agent.py` is 431). It runs one open-weight model, NVIDIA Nemotron 3.5 Super (120B total, 12B active) in its published NVFP4 checkpoint, through NVIDIA's free API catalog endpoint. One system prompt, one loop, no per-task branches.

On the full 89-task run (one attempt each, task time limits as written, no multiplier) it solved **40 of 89: tb_score 0.44944**. It used 38.5M tokens (about 432k per task), so the token penalty is 0.00004 and the **leaderboard score is 0.44939**.

The two ideas that mattered most:
1. **Fix the plumbing before the prompt.** The first full run lost tasks to a wrong time budget, reasoning that ran out of output room and dropped connections. None of that is model skill.
2. **Pace beats parallelism on a shared endpoint.** The free key was throttled to about 5 successful requests per minute for most of the run. With 8 or 4 agents sharing it, each agent got about one call a minute and most tasks ran out of time half done (10 of the first 37 tasks solved). With 2 agents, each got about 1.5 calls a minute and 30 of the last 52 tasks were solved. These are different tasks, so this is not a controlled comparison, but the trajectories show the same thing: time ran out between turns, not inside them.

Built by Touko Ursin with AI agents (Claude): the agents wrote the code, ran every benchmark job and drafted this report. Every number here is recomputable from the repo: `results/v23-full/` holds Harbor's `result.json` and test report for each of the 89 trials, `scripts/numbers.py` gives the card and `scripts/stats.py` the other statistics. Full trajectories and console logs are in the [v1.0-submission release](https://github.com/ToukoUrsin/badger-coder/releases/tag/v1.0-submission).

## 2. Architecture

Harbor runs it with `harbor run -d terminal-bench/terminal-bench-2-1 --agent-import-path agent.agent:BadgerAgent`.

1. **First look.** Before the first model call the agent runs one probe (working directory, files, OS, compilers and tools present, Python version) and puts it in the first message with the task and its own time limit.
2. **Native tools.** Four tools through the OpenAI tool-calling API: `bash` (per-call timeout; the working directory persists), `write_file` (base64 in chunks, so quotes and heredocs are safe), `view_image` (the model is a vision-language model and some tasks hand it pictures) and `finish`.
3. **Time awareness.** The agent reads the task's agent time limit from the Harbor trial, shows it up front, appends "time left" to every tool result and warns once at 75%.
4. **Finish gate.** The first `finish` is answered with "re-check every requirement with commands, then finish again". The second ends the run.
5. **Long thinking is kept.** With thinking on, the model sometimes spends the whole output budget reasoning and never calls a tool. Badger keeps the tail of that reasoning and asks for the next concrete step at the model's medium reasoning effort.
6. **Streaming with a per-call cap.** Every call is streamed and cut at 7 minutes, so one turn cannot eat a 15-minute task.
7. **Compaction.** Above 100k prompt tokens, old tool outputs are cut to their first lines.
8. **Endpoint errors change the input instead of repeating it.** 400: compact and drop images. 422 (the provider's content screen): drop images, then withhold the newest output and tell the model. 429: short retries behind one adaptive request limiter shared by all agents in the process, which backs off on 429, recovers on success and never waits past the task deadline.

Sampling follows the model card for text: temperature 1.0, top_p 0.95, thinking on, for every turn (the card suggests 0.6 for image turns; Badger does not switch).

**Why this model.** Nemotron 3.5 Super is hybrid: 88 layers, of which 40 are Mamba-2, 40 mixture-of-experts and only 8 attention (2 KV heads each). The NVFP4 checkpoint is 75.0 GB and the 16k-token KV cache is about 0.1 GB, so reported VRAM is 75.0 + 0.1 + 2.0 headroom = **77.1 GB** (limit 96 GB). The starter formula taken literally, treating all 88 layers as KV layers, gives 78.5 GB; either way it is under 96. The starter's `estimate_vram.py` crashed on this config (the language-model config is nested under `llm_config`); the repo's copy counts the attention layers instead. NVIDIA's model card reports 62.78 on Terminal-Bench 2.1 with its own harness and 48–62 across six public harnesses, the strongest open model I found that fits the budget at 4-bit or more and has a free endpoint that names the checkpoint. The catalog page names "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4" and "Precision NVFP4". The weights are public and ungated on Hugging Face (licence OpenMDW-1.1). This follows the Kaggle Evaluation and Rules tabs (open weights, 96 GB, Terminal-Bench 2.1); the challenge repo's README with an approved 7–37 GB list is older and still describes Terminal-Bench 2.0.

## 3. What we tried

**Step 0: the starter.** The starter parses a shell command out of markdown. I replaced that with native tool calling, since this model is trained for function calls and parse failures disappear. A 3-task smoke run (fix-git, code-from-image, regex-log) solved 3/3.

**v1: first full run, stopped after 14 tasks (7 solved).** The trajectories showed three bugs:
- *Wrong time budget.* The agent always believed it had 900 s, because Harbor's trial config carries no task path. Tasks with up to 12,000 s were told 15 minutes. Fix: read the limit from the Harbor `Trial` that owns the agent.
- *Thinking ran out of room.* With a 16k output cap the model sometimes reasoned to the cap without a tool call; write-compressor lost 5 of 6 turns this way. Fix: 32k cap, keep the cut-off reasoning and continue at medium effort.
- *Dropped connections.* Long non-streamed calls ended in "connection error" and restarted from zero. Fix: stream every call, cap each at 7 minutes.

**v2: 29 agents at once, then the endpoint pushed back.** v2 solved the easy tasks faster (kv-store-grpc in 61 s) and two long ones in the first minutes. Then: 303 responses of 429 in 15 minutes; Docker ran out of network address pools, so 3 tasks failed before starting; and one task got a 422 "input rejected by content safety screening" that the client retried until its time was gone. I stopped it.

**v2.1–v2.3: living within the endpoint.** The 422 and 429 handling and the shared limiter above came from this step. The main finding was outside the code: after the v2 burst the key never returned to its earlier rate. Idle probes showed a burst of about 8 requests and then about 5–6 successful requests per minute, flat for hours. Two attempted runs at 14 and 6 agents starved; I stopped them rather than report a number that measured the queue. v2.3 asks the model to put independent commands into one call, since every turn costs about 40 s of queueing.

**The scored run (job v23-full).** It started at 4 agents, went to 8 (too many: 0.6 calls per minute per agent), back to 4, and after a stop it finished the last 52 tasks at 2 agents. Each stop cut off the trials in flight; Harbor deletes those on resume and runs them again from scratch. The logs show 119 agent starts for 89 scored trials, so 30 trials were restarted this way. The stops were made for pacing or on a 100-minute clock, never after looking at a trial, and every task has exactly one scored attempt. The first 11 trials ran with agent 2.3.0; the other 78 with 2.3.1, which only changes the limiter's backoff (2.3.0 settled at 4 requests per minute while the key allowed about 9).

## 4. Results

| | value |
|---|---|
| tasks solved | 40 / 89 |
| tb_score | 0.44944 |
| total_tokens | 38,492,736 (about 432k per task) |
| token penalty | 0.0000433 |
| leaderboard_score | 0.44939 |
| failures that ran out of time (ended within 30 s of the limit) | 30 of 49 |
| failures that passed some tests | 29 of 49 (18 missed exactly one test) |

Solved: adaptive-rejection-sampler, bn-fit-modify, build-pmars, build-pov-ray, code-from-image, configure-git-webserver, constraints-scheduling, count-dataset-tokens, crack-7z-hash, custom-memory-heap-crash, db-wal-recovery, distribution-search, extract-elf, feal-differential-cryptanalysis, feal-linear-cryptanalysis, financial-document-processor, fix-code-vulnerability, fix-git, fix-ocaml-gc, git-leak-recovery, git-multibranch, headless-terminal, hf-model-inference, kv-store-grpc, log-summary-date-ranges, modernize-scientific-stack, multi-source-data-merger, nginx-request-logging, overfull-hbox, polyglot-c-py, portfolio-optimization, prove-plus-comm, pypi-server, regex-log, reshard-c4-data, rstan-to-pystan, sparql-university, sqlite-db-truncate, vulnerable-secret, winning-avg-corewars.

Patterns: Badger does well on build, configuration and data-recovery tasks with a clear check (build-pov-ray, configure-git-webserver, db-wal-recovery, pypi-server, nginx-request-logging, sqlite-db-truncate) and on some long scientific ones when it had time (reshard-c4-data, rstan-to-pystan, feal-differential-cryptanalysis, fix-ocaml-gc). It fails most on tasks that need many iterations inside a 15-minute limit (compilers, emulators, ML training) and on tasks whose hidden tests check an edge case it did not think to test.

This is below every public harness NVIDIA reports for the same checkpoint (48.3 to 61.8, and 62.78 with its own). I think the queue explains much of the gap, since most failures ran out of time, but I have not shown that: there is no run of another harness at the same pace.

Token use is small next to the penalty scale (100M tokens per task for the full 0.01), so the penalty decided nothing here; time and request rate were the binding budget.

## 5. Failure analysis

**cancel-async-tasks (56 s, 5 of 6 tests).** Badger wrote `run_tasks` with a semaphore, tested concurrency and cancellation itself, passed the finish gate and stopped. The failed test sends SIGINT while more tasks are queued than the concurrency limit and expects every started task to print its cleanup line; the output had "Task started." twice and "Cleaned up." zero times. The finish gate made the model re-read the requirements, but it re-checked the cases it had already thought of. A gate that asks for one adversarial test per stated behaviour would likely have caught it.

**filter-js-from-html (100 s, 1 of 2 tests).** The filter removed `<script>`, `on*` attributes and `javascript:` URLs and kept clean HTML unchanged, then finished after 7 turns, 100 s into a 20-minute limit. The hidden test runs a list of XSS vectors in a browser; some got through. Same root cause: it confirmed its own examples instead of trying to break its filter.

**openssl-selfsigned-cert (time limit, 5 of 6 tests).** An easy task: Badger made the key, certificate, combined PEM and verification file in a few turns, then spent the rest on a small parsing bug in its Python check script. It got only 8 model turns in 15 minutes because each call waited in the endpoint queue, and the last turn was cut at the output limit mid-thought. This is the most common failure in the run: right approach, not enough turns.

## 6. Borrowed and built

Borrowed (with credit): the MIT-licensed starter in qualiaMachine/MLM26_EfficientCoder (`estimate_vram.py` and the scoring definitions), Harbor and Terminal-Bench 2.1 by their authors, the model and its recommended sampling settings by NVIDIA.

Built: the agent loop, native tool set, time awareness, finish gate, reasoning carry-over, streaming client with per-call cap, compaction, endpoint-error handling and the shared adaptive limiter; the VRAM fix for hybrid Mamba/MoE configs; `scripts/numbers.py`, which computes the card from a Harbor job folder.

## 7. Limitations

- The run was rate-limited, not compute-limited: about 5 successful requests per minute on a free key, with concurrency changed mid-run (8, 4, then 2 agents). The score measures the agent under that queue; with a dedicated server at the same checkpoint I expect more tasks to finish in time. I have not measured that.
- The endpoint is NVIDIA's hosted service. It names the checkpoint and precision, but I cannot show the GPU it runs on; the reported VRAM is for the checkpoint as published.
- mean_wallclock_per_task includes queueing at the endpoint.
- total_tokens is Harbor's server-reported usage, except calls cut by the 7-minute cap, where the server sends none; those are estimated at 3.5 characters per token.
- One sample at temperature 1.0; no variance estimate, and no ablation of the individual mechanisms.
- The system prompt tells the model the server is shared and slow and to batch commands; on a dedicated server that advice costs little but is no longer true.
- The scored run set `AGENT_MAX_BUDGET_SEC=6000`, so the agent stops itself at 100 minutes. Harbor still applied each task's own limit; only two tasks have limits longer than 100 minutes: sam-cell-seg (120 min, failed at the 100-minute self-stop) and build-pov-ray (200 min, solved in 61 min).
- The repo tag adds documentation and results after the run; the agent code is unchanged since commit ddbe3b8 (2.3.1).

With another month: run the checkpoint on my own vLLM server to remove the queue, make the finish gate ask for adversarial checks, and spend leftover time on long tasks instead of stopping early.

## 8. Team contributions

- Touko Ursin (solo team): ran the project and made the calls; the code, benchmark runs and this report were produced by AI agents (Claude) working for him. No closed model is used anywhere in the submitted agent.

## Reproducing

```bash
git clone https://github.com/ToukoUrsin/badger-coder && cd badger-coder && git checkout v1.0-submission
uv venv --python 3.12 && uv pip install -e .
export NVIDIA_API_KEY=...   # free key from build.nvidia.com
LLM_RPM=12 AGENT_MAX_BUDGET_SEC=6000 .venv/bin/harbor run -d terminal-bench/terminal-bench-2-1 \
  --agent-import-path agent.agent:BadgerAgent -m nvidia/nemotron-3.5-super-vl-120b-a12b -n 2
python scripts/numbers.py jobs/<job-id>
```
