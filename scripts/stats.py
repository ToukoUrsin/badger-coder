#!/usr/bin/env python3
"""Statistics quoted in WRITEUP.md, computed from a Harbor job folder.

    python scripts/stats.py results/v23-full [--logs DIR] [--out results/stats.json]

Needs per-trial result.json and verifier/ctrf.json (both are in results/v23-full).
--logs: folder with the run's console logs (in the release tarball); counts agent starts.
"""
import json, sys, glob, re
from pathlib import Path

job = Path(sys.argv[1])
arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None
rows = []
for f in sorted(job.glob("*/result.json")):
    d = json.loads(f.read_text())
    rew = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0.0
    ae = d.get("agent_execution") or {}
    p = q = None
    c = f.parent / "verifier" / "ctrf.json"
    if c.exists():
        s = json.loads(c.read_text())["results"]["summary"]
        p, q = s.get("passed"), s.get("failed")
    rows.append({"task": d["task_name"].split("/")[-1], "reward": rew, "started_at": d.get("started_at"),
                 "tests_passed": p, "tests_failed": q,
                 "exception": (d.get("exception_info") or {}).get("exception_type")})
rows.sort(key=lambda r: r["started_at"])
fails = [r for r in rows if r["reward"] < 1]
near = [r for r in fails if (r["tests_passed"] or 0) > 0 and (r["tests_failed"] or 0) > 0]
cut = "2026-12-02T14:00"
early = [r for r in rows if r["started_at"] < cut]
late = [r for r in rows if r["started_at"] >= cut]
out = {
    "n_trials": len(rows), "n_solved": len(rows) - len(fails),
    "failures": len(fails),
    "failures_passing_some_tests": len(near),
    "failures_missing_exactly_one_test": sum(1 for r in near if r["tests_failed"] == 1),
    "started_before_14UTC_at_4_to_8_agents": {"trials": len(early), "solved": sum(r["reward"] >= 1 for r in early)},
    "started_after_14UTC_at_2_agents": {"trials": len(late), "solved": sum(r["reward"] >= 1 for r in late)},
    "order": [[r["started_at"], r["task"], r["reward"], r["tests_passed"], r["tests_failed"]] for r in rows],
}
if arg("--logs"):
    starts = 0
    for f in glob.glob(arg("--logs") + "/*.log"):
        starts += len(re.findall(r"badger 2\.3\.\d+: model=.*time_budget", Path(f).read_text(errors="ignore")))
    out["agent_starts_in_logs"] = starts
    out["trials_restarted_after_job_stops"] = starts - len(rows)
s = json.dumps(out, indent=1)
if arg("--out"):
    Path(arg("--out")).write_text(s)
print(json.dumps({k: v for k, v in out.items() if k != "order"}, indent=1))
