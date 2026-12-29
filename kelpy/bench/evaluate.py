"""Score drift detectors on streams with a known drift point.

Two contestants, same windows, same patience rule:

- Kelpy:      the modality-agnostic engine on all feature groups.
- Dashboard:  what a team has today in a tracing tool, threshold alerts on a few
              scalar metrics (success rate, latency, tokens, errors). Implemented
              as a z-test on window means vs the reference, which is a *generous*
              version of a dashboard alert.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..engine import DriftDetector, FeatureFrame, StreamMonitor


@dataclass
class Score:
    method: str
    condition: str
    drift_at: int | None
    alarm_at: int | None
    detected: bool  # every check in the alarm's streak includes drifted samples
    false_alarm: bool  # any other alarm, including one whose streak began before onset
    delay: int | None  # samples between onset and alarm
    explanation: str = ""


def _score(method, condition, drift_at, alarm_at, streak_start, explanation="") -> Score:
    """A check at stream position ``end`` covers samples [end - window, end), so it
    includes drifted samples only if end > drift_at. The alarm counts as a
    detection only if the first check of its streak already does."""
    if drift_at is None:
        return Score(method, condition, None, alarm_at, False, alarm_at is not None, None, explanation)
    detected = alarm_at is not None and streak_start > drift_at
    false_alarm = alarm_at is not None and not detected
    return Score(method, condition, drift_at, alarm_at, detected, false_alarm,
                 (alarm_at - drift_at) if detected else None, explanation)


# --------------------------------------------------------------------------- Kelpy


def run_kelpy(stream: FeatureFrame, drift_at: int | None, condition: str, ref_size=200, window=100, stride=25,
              patience=2, alpha=0.01, seed=0) -> Score:
    mon = StreamMonitor(DriftDetector(alpha=alpha, seed=seed), ref_size, window, stride, patience)
    res = mon.run(stream)
    rep = res.alarm_report()
    return _score("kelpy", condition, drift_at, res.alarm_index, res.streak_start, rep.explain() if rep else "")


# --------------------------------------------------------------------------- dashboard baseline


def run_dashboard(metrics: np.ndarray, names: list[str], drift_at: int | None, condition: str, ref_size=200,
                  window=100, stride=25, patience=2, z=3.0) -> Score:
    """Alert when any metric's window mean leaves reference mean +- z standard errors."""
    metrics = np.asarray(metrics, float)
    ref = metrics[:ref_size]
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    streak, start, end = 0, None, ref_size + window
    while end <= len(metrics):
        w = metrics[end - window:end]
        zs = np.abs(w.mean(0) - mu) / (sd / np.sqrt(window))
        fired = zs > z
        streak = streak + 1 if fired.any() else 0
        if streak == 1:
            start = end
        if streak >= patience:
            j = int(np.argmax(zs))
            return _score("dashboard", condition, drift_at, end, start, f"{names[j]} moved (z={zs[j]:.1f})")
        end += stride
    return _score("dashboard", condition, drift_at, None, None)


def to_rows(scores: list[Score]) -> list[dict]:
    return [asdict(s) for s in scores]


def summary_table(scores: list[Score]) -> str:
    """Markdown table: one row per condition, Kelpy vs dashboard side by side."""
    by = {}
    for s in scores:
        by.setdefault(s.condition, {})[s.method] = s

    def cell(s: Score | None) -> str:
        if s is None:
            return "-"
        if s.drift_at is None:
            return "false alarm" if s.false_alarm else "quiet (correct)"
        if s.false_alarm:
            return "early false alarm"
        return f"caught, delay {s.delay}" if s.detected else "missed"

    lines = ["| condition | kelpy | dashboard | kelpy says |", "|---|---|---|---|"]
    for cond, d in by.items():
        k = d.get("kelpy")
        lines.append(f"| {cond} | {cell(k)} | {cell(d.get('dashboard'))} | {k.explanation if k else ''} |")
    return "\n".join(lines)
