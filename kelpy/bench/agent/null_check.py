"""How often does the tool-call test fire when nothing changed?

    python -m kelpy.bench.agent.null_check real runs/*.jsonl --reps 200
    python -m kelpy.bench.agent.null_check sim --n 500 1000 --streams 400

``real``: shuffle each run's pre-drift episodes, which removes any change over
time, then monitor the shuffled stream (agent-bench settings).
``sim``:  simulated no-drift streams with task-structured tool calls (library
defaults), plus streams where the agent starts skipping a step, to check that
the test still detects drift.

The tool-call test's own level is alpha / number of groups (Bonferroni inside
the detector), so with two groups and alpha 0.01 the target is 0.5% of checks.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy import stats

from ...adapters.agent import episodes_to_frame, load_episodes
from ...engine import DriftDetector, FeatureFrame, StreamMonitor
from .run import repair_tool_names
from .sim import simulate_episodes

GROUP = "trajectory"


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    a = (1 - conf) / 2
    lo = stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def _monitor(frame: FeatureFrame, seed: int, alpha: float, **kw):
    res = StreamMonitor(DriftDetector(alpha=alpha, seed=seed), **kw).run(frame, stop_at_alarm=False)
    level = alpha / len(frame.groups)
    fires = sum(c.report.groups[GROUP].p_value < level for c in res.checks)
    return fires, len(res.checks), res.alarmed, level


def _line(label, fires, checks, alarmed, streams, level):
    lo, hi = clopper_pearson(fires, checks)
    return (f"{label}: tool-call test fired on {fires}/{checks} checks = {fires / checks:.2%} "
            f"(95% CI {lo:.2%}-{hi:.2%}, target <= {level:.2%}); "
            f"streams with an alarm {alarmed}/{streams} = {alarmed / streams:.1%}")


def real(files: list[Path], reps: int, alpha: float, ref_size=150, window=50, stride=10, patience=2) -> None:
    tot = [0, 0, 0, 0]
    for f in files:
        eps = repair_tool_names(sorted(load_episodes(f), key=lambda e: e.get("index", 0)))
        drift_at = eps[0].get("drift_at") or len(eps)
        frame = episodes_to_frame(eps[:drift_at])
        rng = np.random.default_rng(0)
        fires = checks = alarmed = 0
        for r in range(reps):
            fi, ch, al, level = _monitor(frame.take(rng.permutation(len(frame))), r, alpha, ref_size=ref_size,
                                         window=window, stride=stride, patience=patience)
            fires, checks, alarmed = fires + fi, checks + ch, alarmed + al
        print(_line(f"{f.name} ({drift_at} pre-drift episodes)", fires, checks, alarmed, reps, level), flush=True)
        tot = [tot[0] + fires, tot[1] + checks, tot[2] + alarmed, tot[3] + reps]
    print(_line("all runs (shared task sequence, not independent)", *tot, level))


def sim(ns: list[int], streams: int, alpha: float, skip_rate: float, ref_size=200, window=100, stride=25,
        patience=2) -> None:
    for n in ns:
        fires = checks = alarmed = 0
        for s in range(streams):
            rng = np.random.default_rng(10_000 * n + s)
            fi, ch, al, level = _monitor(episodes_to_frame(simulate_episodes(n, rng)), s, alpha, ref_size=ref_size,
                                         window=window, stride=stride, patience=patience)
            fires, checks, alarmed = fires + fi, checks + ch, alarmed + al
        print(_line(f"sim, {n} runs, no drift, {streams} streams", fires, checks, alarmed, streams, level), flush=True)
    # Detection: drift starts halfway through a 500-run stream.
    n, onset = 500, 250
    caught = 0
    for s in range(min(streams, 100)):
        rng = np.random.default_rng(777 + s)
        eps = simulate_episodes(onset, rng) + simulate_episodes(n - onset, rng, skip_rate=skip_rate)
        res = StreamMonitor(DriftDetector(alpha=alpha, seed=s), ref_size, window, stride, patience).run(
            episodes_to_frame(eps))
        first = res.alarm_index is not None and res.alarm_index - (patience - 1) * stride > onset
        caught += bool(first)
    k = min(streams, 100)
    print(f"sim, {n} runs, agent skips get_product on {skip_rate:.0%} of orders from run {onset}: "
          f"caught after onset in {caught}/{k} streams")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("real")
    r.add_argument("files", nargs="+", type=Path)
    r.add_argument("--reps", type=int, default=200)
    s = sub.add_parser("sim")
    s.add_argument("--n", type=int, nargs="+", default=[500, 1000])
    s.add_argument("--streams", type=int, default=400)
    s.add_argument("--skip-rate", type=float, default=0.3)
    for q in (r, s):
        q.add_argument("--alpha", type=float, default=0.01)
    a = p.parse_args(argv)
    t = time.time()
    if a.mode == "real":
        real(a.files, a.reps, a.alpha)
    else:
        sim(a.n, a.streams, a.alpha, a.skip_rate)
    print(f"({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
