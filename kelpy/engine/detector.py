"""Drift detector and stream monitor.

DriftDetector compares one window against a fitted reference.
StreamMonitor slides a window over a stream and decides when to raise an alarm.
Both are modality-agnostic: they only see FeatureFrames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA

from .frame import FeatureFrame
from .twosample import TestResult, _median_bandwidth, chi2_runmax_test, chi2_test, ks_test, mmd_test, runmax_test

CATEGORICAL_TESTS = {"chi2+runmax": chi2_runmax_test, "chi2": chi2_test, "runmax": runmax_test}


@dataclass
class DriftReport:
    drift: bool
    p_value: float  # Bonferroni-combined over the alarm groups
    groups: dict[str, TestResult] = field(default_factory=dict)
    # groups that are tested and reported but left out of the drift decision
    report_only: frozenset[str] = frozenset()
    alpha: float = 0.01

    def culprit(self) -> str | None:
        """Alarm group with the strongest evidence of drift."""
        alarm = [g for g in self.groups if g not in self.report_only]
        if not alarm:
            return None
        return min(alarm, key=lambda g: self.groups[g].p_value)

    def notices(self) -> dict[str, TestResult]:
        """Report-only groups that changed at level alpha (each tested on its own)."""
        return {g: r for g, r in self.groups.items() if g in self.report_only and r.p_value < self.alpha}

    def explain(self, k: int = 3) -> str:
        if not self.drift:
            msg = f"no drift (p={self.p_value:.3g})"
        else:
            g = self.culprit()
            r = self.groups[g]
            top = ", ".join(f"{name} ({score:.2f})" for name, score in r.top(k))
            msg = f"drift (p={self.p_value:.3g}) in group '{g}' via {r.test}; top: {top}"
            if r.new_tokens and any(name == "<new>" or name in r.new_tokens for name, _ in r.top(k)):
                msg += "; <new> = " + ", ".join(f"{t} x{c}" for t, c in list(r.new_tokens.items())[:k])
        for g, r in self.notices().items():
            top = ", ".join(f"{name} ({score:.2f})" for name, score in r.top(k))
            msg += f"; also changed (report only): '{g}' (p={r.p_value:.3g}; {top})"
        return msg


class DriftDetector:
    """Fit on a reference window, then test any later window against it.

    Parameters
    ----------
    alpha: significance level for a single check.
    max_dim: embeddings are projected onto this many principal components
        (fitted on the reference) before the MMD test.
    max_samples: windows larger than this are subsampled for the MMD test.
    n_perm: permutations for the MMD p-value.
    n_perm_categorical: run-level permutations for the categorical p-value.
        Counts are cheap to permute, so this can be much larger than ``n_perm``.
    categorical_test: test for categorical groups (tool-call tokens). "chi2+runmax"
        (default) combines the chi-square on token totals with the largest
        per-token difference in counts per run; "chi2" and "runmax" use one alone.
    """

    def __init__(self, alpha: float = 0.01, max_dim: int = 32, max_samples: int = 400, n_perm: int = 200, seed: int = 0,
                 n_perm_categorical: int = 2000, categorical_test: str = "chi2+runmax"):
        if categorical_test not in CATEGORICAL_TESTS:
            raise ValueError(f"categorical_test must be one of {sorted(CATEGORICAL_TESTS)}")
        self.alpha = alpha
        self.max_dim = max_dim
        self.max_samples = max_samples
        self.n_perm = n_perm
        self.n_perm_categorical = n_perm_categorical
        self.categorical_test = categorical_test
        self.rng = np.random.default_rng(seed)
        self.reference: FeatureFrame | None = None
        self._pca: dict[str, PCA] = {}
        self._bandwidth: dict[str, float] = {}

    # -------------------------------------------------------------------- fitting
    def fit(self, reference: FeatureFrame) -> "DriftDetector":
        self.reference = reference
        self._pca.clear()
        self._bandwidth.clear()
        self._ref_emb: dict[str, np.ndarray] = {}
        for name, g in reference.groups.items():
            if g.kind != "embedding":
                continue
            X = g.data
            # Fit the projection on one half and keep the other half as the
            # reference sample. If the PCA saw the reference sample, that sample
            # would look systematically different from any new data (overfit
            # components), and every window would be flagged as drift.
            perm = self.rng.permutation(len(X))
            fit_idx, ref_idx = perm[: len(X) // 2], perm[len(X) // 2 :]
            k = min(self.max_dim, X.shape[1], len(fit_idx) - 1)
            pca = PCA(n_components=k, random_state=0).fit(X[fit_idx])
            self._pca[name] = pca
            Z = self._standardize(name, pca.transform(X[ref_idx]))
            self._ref_emb[name] = Z
            # Fix the kernel bandwidth on the reference so it can't adapt to the drift.
            self._bandwidth[name] = _median_bandwidth(Z, self.rng)
        return self

    def _standardize(self, name: str, Z: np.ndarray) -> np.ndarray:
        sd = np.sqrt(self._pca[name].explained_variance_) + 1e-9
        return Z / sd

    def _sub(self, A: np.ndarray) -> np.ndarray:
        if len(A) > self.max_samples:
            A = A[self.rng.choice(len(A), self.max_samples, replace=False)]
        return A

    # -------------------------------------------------------------------- testing
    def test(self, current: FeatureFrame) -> DriftReport:
        if self.reference is None:
            raise RuntimeError("call fit() first")
        results: dict[str, TestResult] = {}
        for name, ref_g in self.reference.groups.items():
            cur_g = current.groups[name]
            if ref_g.kind == "numeric":
                results[name] = ks_test(ref_g.data, cur_g.data, ref_g.names)
            elif ref_g.kind == "categorical":
                test = CATEGORICAL_TESTS[self.categorical_test]
                results[name] = test(ref_g.data, cur_g.data, n_perm=self.n_perm_categorical, rng=self.rng)
            else:
                pca = self._pca[name]
                X = self._sub(self._ref_emb[name])
                Y = self._standardize(name, pca.transform(self._sub(cur_g.data)))
                names = [f"pc{i}" for i in range(X.shape[1])]
                results[name] = mmd_test(
                    X, Y, n_perm=self.n_perm, rng=self.rng, bandwidth=self._bandwidth[name], feature_names=names
                )
        report_only = frozenset(n for n, g in self.reference.groups.items() if not g.alarm)
        alarm = [r for n, r in results.items() if n not in report_only]
        p = min(1.0, min(r.p_value for r in alarm) * len(alarm)) if alarm else 1.0
        return DriftReport(drift=p < self.alpha, p_value=p, groups=results, report_only=report_only, alpha=self.alpha)


@dataclass
class Check:
    index: int  # stream position at the end of the tested window
    report: DriftReport


@dataclass
class MonitorResult:
    checks: list[Check]
    alarm_index: int | None  # stream position where the alarm fired, None if never
    streak_start: int | None = None  # position of the first check in the alarm's streak

    @property
    def alarmed(self) -> bool:
        return self.alarm_index is not None

    def alarm_report(self) -> DriftReport | None:
        for c in self.checks:
            if c.index == self.alarm_index:
                return c.report
        return None


class StreamMonitor:
    """Sliding-window monitoring of a stream against a fixed reference.

    The first ``ref_size`` samples form the reference. After that, every
    ``stride`` samples the last ``window`` samples are tested. An alarm fires
    after ``patience`` consecutive drift checks, which suppresses one-off false
    alarms from repeated testing.
    """

    def __init__(self, detector: DriftDetector, ref_size: int = 200, window: int = 100, stride: int = 25, patience: int = 2):
        self.detector = detector
        self.ref_size = ref_size
        self.window = window
        self.stride = stride
        self.patience = patience

    def run(self, stream: FeatureFrame, stop_at_alarm: bool = True) -> MonitorResult:
        if len(stream) < self.ref_size + self.window:
            raise ValueError("stream is shorter than ref_size + window")
        self.detector.fit(stream.slice(0, self.ref_size))
        checks: list[Check] = []
        streak, alarm, start, alarm_start = 0, None, None, None
        end = self.ref_size + self.window
        while end <= len(stream):
            report = self.detector.test(stream.slice(end - self.window, end))
            checks.append(Check(end, report))
            streak = streak + 1 if report.drift else 0
            if streak == 1:
                start = end
            if streak >= self.patience and alarm is None:
                alarm, alarm_start = end, start
                if stop_at_alarm:
                    break
            end += self.stride
        return MonitorResult(checks, alarm, alarm_start)
