#!/usr/bin/env python3
"""Compute the submission-card numbers from a Harbor job directory.

    python scripts/numbers.py jobs/<job-id> [--out numbers.json]

Same definitions as the competition's Evaluation tab:
  tb_score          = mean of .verifier_result.rewards.reward over all trials (missing = 0)
  total_tokens      = sum of agent_result.n_input_tokens + n_output_tokens
  leaderboard_score = tb_score - min(0.01, 0.01 * (total_tokens / 89) / 1e8)
"""
import json
import sys
from datetime import datetime
from pathlib import Path


def parse_t(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def main():
    job = Path(sys.argv[1])
    out = None
    if "--out" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--out") + 1])
    rows = []
    for f in sorted(job.glob("*/result.json")):
        d = json.loads(f.read_text())
        vr = d.get("verifier_result") or {}
        rew = ((vr.get("rewards") or {}).get("reward")) or 0.0
        ar = d.get("agent_result") or {}
        ae = d.get("agent_execution") or {}
        t0, t1 = parse_t(ae.get("started_at")), parse_t(ae.get("finished_at"))
        rows.append({
            "task": d.get("task_name"),
            "reward": rew,
            "n_input_tokens": ar.get("n_input_tokens") or 0,
            "n_output_tokens": ar.get("n_output_tokens") or 0,
            "agent_sec": (t1 - t0).total_seconds() if t0 and t1 else None,
            "exception": (d.get("exception_info") or {}).get("exception_type"),
        })
    n = len(rows)
    total_tokens = sum(r["n_input_tokens"] + r["n_output_tokens"] for r in rows)
    tb = sum(r["reward"] for r in rows) / n if n else 0.0
    penalty = min(0.01, 0.01 * (total_tokens / 89) / 100_000_000)
    secs = [r["agent_sec"] for r in rows if r["agent_sec"] is not None]
    mean_sec = sum(secs) / len(secs) if secs else 0
    res = {
        "job": job.name,
        "n_trials": n,
        "n_solved": sum(1 for r in rows if r["reward"] >= 1.0),
        "tb_score": round(tb, 5),
        "total_tokens": total_tokens,
        "token_penalty": round(penalty, 7),
        "leaderboard_score": f"{tb - penalty:.5f}",
        "mean_wallclock_per_task": f"{int(mean_sec // 60)}m {int(mean_sec % 60)}s",
        "exceptions": {e: sum(1 for r in rows if r["exception"] == e) for e in {r["exception"] for r in rows if r["exception"]}},
        "per_task": rows,
    }
    s = json.dumps(res, indent=1)
    if out:
        out.write_text(s)
    summary = {k: v for k, v in res.items() if k != "per_task"}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
