"""Two-sample tests: is the current window drawn from the reference distribution?

Each test returns a TestResult with a p-value and per-feature attribution scores,
so a detection can say *what* changed, not just *that* something changed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class TestResult:
    test: str
    statistic: float
    p_value: float
    # feature name -> score (higher = contributes more to the detected shift)
    attribution: dict[str, float] = field(default_factory=dict)

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.attribution.items(), key=lambda kv: -kv[1])[:k]


# ----------------------------------------------------------------------------- MMD


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def _median_bandwidth(Z: np.ndarray, rng: np.random.Generator, max_points: int = 500) -> float:
    if len(Z) > max_points:
        Z = Z[rng.choice(len(Z), max_points, replace=False)]
    d = _sq_dists(Z, Z)
    med = np.median(d[np.triu_indices_from(d, k=1)])
    return float(med) if med > 0 else 1.0


def _mmd2_unbiased(K: np.ndarray, n: int) -> float:
    """Unbiased MMD^2 from a pooled kernel matrix whose first n rows are sample X."""
    m = K.shape[0] - n
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    sxx = (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
    syy = (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
    return float(sxx + syy - 2.0 * Kxy.mean())


def mmd_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 200,
    rng: np.random.Generator | None = None,
    bandwidth: float | None = None,
    feature_names: list[str] | None = None,
) -> TestResult:
    """Kernel two-sample test (RBF kernel, median heuristic, permutation p-value).

    Attribution: absolute standardized mean shift per dimension. For PCA inputs
    this says which principal directions moved.
    """
    rng = rng or np.random.default_rng(0)
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    n = len(X)
    Z = np.vstack([X, Y])
    bw = bandwidth if bandwidth is not None else _median_bandwidth(Z, rng)
    K = np.exp(-_sq_dists(Z, Z) / bw)
    observed = _mmd2_unbiased(K, n)

    N = len(Z)
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(N)
        null[i] = _mmd2_unbiased(K[np.ix_(p, p)], n)
    exceed = int((null >= observed).sum())
    p_value = (exceed + 1) / (n_perm + 1)
    if exceed == 0:
        # The permutation floor 1/(n_perm+1) is too coarse once p-values are
        # Bonferroni-corrected across groups; extrapolate the tail instead.
        z = (observed - null.mean()) / (null.std() + 1e-12)
        p_value = min(p_value, float(stats.norm.sf(z)))

    sd = X.std(0) + 1e-9
    shift = np.abs(Y.mean(0) - X.mean(0)) / sd
    names = feature_names or [f"dim{i}" for i in range(X.shape[1])]
    return TestResult("mmd", observed, p_value, dict(zip(names, shift.tolist())))


# ----------------------------------------------------------------------------- KS


def ks_test(X: np.ndarray, Y: np.ndarray, feature_names: list[str]) -> TestResult:
    """Per-feature Kolmogorov-Smirnov tests, Bonferroni-combined."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    stats_, pvals = [], []
    for j in range(X.shape[1]):
        xj, yj = X[:, j], Y[:, j]
        if np.ptp(np.concatenate([xj, yj])) == 0:  # constant feature: nothing to test
            stats_.append(0.0)
            pvals.append(1.0)
            continue
        r = stats.ks_2samp(xj, yj)
        stats_.append(float(r.statistic))
        pvals.append(float(r.pvalue))
    d = len(pvals)
    p = min(1.0, min(pvals) * d) if d else 1.0
    return TestResult("ks", max(stats_) if stats_ else 0.0, p, dict(zip(feature_names, stats_)))


# ----------------------------------------------------------------------------- chi-square


def chi2_test(ref_tokens: list[list[str]], cur_tokens: list[list[str]], min_expected: float = 5.0) -> TestResult:
    """Chi-square test on aggregated token counts (reference vs current window).

    Tokens too rare to test reliably are pooled into "<rare>". Tokens never seen
    in the reference are pooled into "<new>" so that brand-new behaviour (a tool
    never called before) is visible as its own signal.
    """
    ref = Counter(t for toks in ref_tokens for t in toks)
    cur = Counter(t for toks in cur_tokens for t in toks)
    n_ref, n_cur = sum(ref.values()), sum(cur.values())
    if n_ref == 0 or n_cur == 0:
        return TestResult("chi2", 0.0, 1.0)

    new = sum(c for t, c in cur.items() if t not in ref)
    vocab = sorted(ref)
    frac_cur = n_cur / (n_ref + n_cur)
    rows_ref, rows_cur, labels = [], [], []
    rare_ref = rare_cur = 0
    for t in vocab:
        total = ref[t] + cur.get(t, 0)
        if min(total * frac_cur, total * (1 - frac_cur)) < min_expected:
            rare_ref += ref[t]
            rare_cur += cur.get(t, 0)
            continue
        rows_ref.append(ref[t])
        rows_cur.append(cur.get(t, 0))
        labels.append(t)
    for label, r, c in (("<rare>", rare_ref, rare_cur), ("<new>", 0, new)):
        if r + c > 0:
            rows_ref.append(r)
            rows_cur.append(c)
            labels.append(label)
    if len(labels) < 2:
        return TestResult("chi2", 0.0, 1.0)

    table = np.array([rows_ref, rows_cur], dtype=float)
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    resid = np.abs((table[1] - expected[1]) / np.sqrt(expected[1] + 1e-9))
    return TestResult("chi2", float(chi2), float(p), dict(zip(labels, resid.tolist())))
