# badger-coder

A terminal agent for [Terminal-Bench 2.1](https://www.tbench.ai/), written for the Kaggle community competition
[Badger Code / OpenAgent-Coding](https://www.kaggle.com/competitions/OpenAgent-Coding). It runs on one open-weight model,
**NVIDIA Nemotron 3.5 Super VL 120B-A12B in NVFP4**, through [Harbor](https://www.harborframework.com/).

Built by Touko Ursin with AI agents (Claude): the agents wrote the code, ran the benchmark and wrote the report.

## Result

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

40 of 89 tasks solved on the full Terminal-Bench 2.1 run (job v23-full, one attempt per task). Per-task rows: [results/numbers.json](results/numbers.json); Harbor's result.json and test report for every trial: [results/v23-full](results/v23-full); other statistics: `python scripts/stats.py results/v23-full` ([results/stats.json](results/stats.json)); trajectories and console logs: [release tarball](https://github.com/ToukoUrsin/badger-coder/releases/tag/v1.0-submission). Report: [WRITEUP.md](WRITEUP.md).

## Run it

```bash
uv venv --python 3.12 && uv pip install -e .
export NVIDIA_API_KEY=...            # free key from build.nvidia.com
LLM_RPM=12 AGENT_MAX_BUDGET_SEC=6000 .venv/bin/harbor run -d terminal-bench/terminal-bench-2-1 \
  --agent-import-path agent.agent:BadgerAgent \
  -m nvidia/nemotron-3.5-super-vl-120b-a12b -n 2      # settings of the last 52 scored tasks
python scripts/numbers.py jobs/<job-id>   # tb_score, total_tokens, leaderboard_score, mean wallclock
```

Settings (environment variables): `LLM_BASE_URL` (default `https://integrate.api.nvidia.com/v1`), `LLM_MODEL`,
`LLM_API_KEY` (falls back to `NVIDIA_API_KEY`), `LLM_RPM` (client-side request cap per process),
`AGENT_MAX_BUDGET_SEC` (optional cap on the agent's own time budget; it can only make the agent stop earlier than the task limit).
Any OpenAI-compatible server that serves the same checkpoint (for example vLLM with
`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`) works through `LLM_BASE_URL` and `LLM_MODEL`.

## Model and memory budget

- Model: `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (open weights, public and ungated on Hugging Face, licence OpenMDW-1.1; NVFP4 = 4-bit floating point weights).
- Served by: NVIDIA API catalog, model id `nvidia/nemotron-3.5-super-vl-120b-a12b`; its model page lists the NVFP4 checkpoint and "Precision NVFP4".
- Reported VRAM (`python estimate_vram.py nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`):
  75.0 GB weights + 0.1 GB KV cache at 16k tokens (only 8 of the 88 layers are attention layers; the rest are Mamba-2 and MoE layers)
  + 2.0 GB headroom = **77.1 GB** (limit 96 GB). The Mamba state at batch 1 is about 0.2 GB and fits inside the headroom.
  The starter's estimator could not read this hybrid config; `estimate_vram.py` here is the starter's script with that fixed.

## How the agent works

`agent/agent.py` is one loop for every task (no per-task branches):

1. Probe the container (working directory, files, OS, available tools) and show it with the task and the task's own time limit.
2. Native tool calling with four tools: `bash` (per-call timeout, working directory kept between calls), `write_file` (base64, chunked, so any content is safe),
   `view_image` (the model is a vision-language model) and `finish`.
3. Every tool result ends with the time left; a warning comes at 75% of the budget.
4. Finish gate: the first `finish` is answered with a request to re-check every requirement with commands; the second one ends the run.
5. Reasoning that hits the output limit is kept (its tail) and the next turn runs at the model's medium reasoning effort, so a long think is not wasted.
6. Context compaction once the prompt passes 100k tokens: old tool outputs are cut first.
7. Endpoint refusals are handled instead of retried blindly: 400 → compact and drop images, 422 (the provider's input screen) → drop images, then withhold the newest output, 429 → quick retries.

`agent/llm.py` streams each call (long generations stay alive and a turn can be capped at 7 minutes) and keeps a client-side request limiter.

## Notes on the numbers

- `total_tokens` is Harbor's `n_input_tokens + n_output_tokens` summed over the 89 trials. When a streamed call was cut by the per-call cap the server sends no usage; those calls are counted with an estimate of 3.5 characters per token.
- The free NVIDIA endpoint limited this key to about 5 successful requests per minute from 07:50 UTC on 2026-12-02 (after a 29-agent burst). The scored job ran at 8, then 4, then 2 agents (the last 52 tasks at 2), with `LLM_RPM=12 AGENT_MAX_BUDGET_SEC=6000`. Trials that a job stop interrupted were deleted by Harbor and run again from scratch (119 agent starts for 89 trials, so 30 restarts; stops were for pacing or on a clock, never after looking at a trial); each task has exactly one scored attempt. The first 11 trials ran with agent 2.3.0, the other 78 with 2.3.1 (limiter backoff only).
- `AGENT_MAX_BUDGET_SEC=6000` made the agent stop itself at 100 minutes on the two tasks with longer limits (sam-cell-seg: failed; build-pov-ray: solved in 61 min). Harbor applied every task's own limit.
- No closed-weight model is called anywhere in the agent. Development used Claude agents to write code, not to run tasks.

## Credits

- Started from the MIT-licensed starter in [qualiaMachine/MLM26_EfficientCoder](https://github.com/qualiaMachine/MLM26_EfficientCoder) (`estimate_vram.py` and the `numbers` definitions come from there).
- Terminal-Bench 2.1 and Harbor by their authors; the model by NVIDIA.

## Licence

MIT, see [LICENSE](LICENSE).
