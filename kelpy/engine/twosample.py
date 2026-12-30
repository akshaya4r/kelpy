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
    # categorical only: tokens pooled into "<new>" (unseen in the reference) -> count in the window
    new_tokens: dict[str, int] = field(default_factory=dict)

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


# ----------------------------------------------------------------------------- run-level helpers


def _run_counts(ref_tokens, cur_tokens) -> tuple[np.ndarray, list[str]]:
    """One row of token counts per run (reference runs first), over the pooled vocabulary."""
    runs = list(ref_tokens) + list(cur_tokens)
    vocab = sorted({t for toks in runs for t in toks})
    col = {t: j for j, t in enumerate(vocab)}
    C = np.zeros((len(runs), len(vocab)))
    for i, toks in enumerate(runs):
        for t in toks:
            C[i, col[t]] += 1
    return C, vocab


def _split_masks(N: int, n: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """B random reassignments of N runs: 1 marks the n runs put on the reference side."""
    order = np.argsort(rng.random((B, N)), axis=1)
    mask = np.zeros((B, N))
    np.put_along_axis(mask, order[:, :n], 1.0, axis=1)
    return mask


# ----------------------------------------------------------------------------- chi-square


def _chi2_stats(R: np.ndarray, U: np.ndarray, min_expected: float) -> np.ndarray:
    """Chi-square statistic of the pooled table, for many splits at once.

    R and U are (B, V) token counts of the reference and current side of B
    splits, over a vocabulary of V tokens. Pooling follows ``chi2_test``: tokens
    absent from the reference side go to "<new>", rare ones to "<rare>".
    """
    n_ref, n_cur = R.sum(1, keepdims=True), U.sum(1, keepdims=True)
    N = n_ref + n_cur
    T = R + U
    frac = n_cur / N
    in_ref = R > 0
    rare = in_ref & (np.minimum(T * frac, T * (1 - frac)) < min_expected)
    keep = in_ref & ~rare

    def contrib(r, c):  # Pearson contribution of one column, (r, c) observed
        t = r + c
        with np.errstate(divide="ignore", invalid="ignore"):
            e_r, e_c = t * n_ref / N, t * n_cur / N
            out = (r - e_r) ** 2 / e_r + (c - e_c) ** 2 / e_c
        return np.where(t > 0, out, 0.0)

    stat = (contrib(R, U) * keep).sum(1, keepdims=True)
    rare_r, rare_c = (R * rare).sum(1, keepdims=True), (U * rare).sum(1, keepdims=True)
    new_c = (U * ~in_ref).sum(1, keepdims=True)
    stat = stat + contrib(rare_r, rare_c) + contrib(np.zeros_like(new_c), new_c)
    n_cols = keep.sum(1, keepdims=True) + (rare_r + rare_c > 0) + (new_c > 0)
    valid = (n_cols >= 2) & (n_ref > 0) & (n_cur > 0)
    return np.where(valid, stat, 0.0)[:, 0]


def chi2_test(ref_tokens: list[list[str]], cur_tokens: list[list[str]], min_expected: float = 5.0,
              n_perm: int = 2000, rng: np.random.Generator | None = None) -> TestResult:
    """Chi-square statistic on aggregated token counts, with a run-level permutation p-value.

    Tokens too rare to test reliably are pooled into "<rare>". Tokens never seen
    in the reference are pooled into "<new>" so that brand-new behaviour (a tool
    never called before) is visible as its own signal.

    The p-value comes from reassigning whole samples (runs) between reference
    and window, not from the chi-square distribution. Tokens from one run are
    correlated (a task fixes most of its tool sequence), so the analytic
    p-value, which treats every token as independent, fires far too often.
    """
    rng = rng or np.random.default_rng(0)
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
    chi2, _, _, expected = stats.chi2_contingency(table, correction=False)
    resid = np.abs((table[1] - expected[1]) / np.sqrt(expected[1] + 1e-9))

    C, _ = _run_counts(ref_tokens, cur_tokens)
    n = len(ref_tokens)
    observed = _chi2_stats(C[:n].sum(0)[None], C[n:].sum(0)[None], min_expected)[0]
    R = _split_masks(len(C), n, n_perm, rng) @ C
    null = _chi2_stats(R, C.sum(0)[None] - R, min_expected)
    exceed = int((null >= observed - 1e-9 * max(1.0, observed)).sum())
    p_value = (exceed + 1) / (n_perm + 1)
    if exceed == 0:
        # As in mmd_test: the permutation floor is too coarse after Bonferroni
        # across groups, so extrapolate the tail. Only used below the floor.
        z = (observed - null.mean()) / (null.std() + 1e-12)
        p_value = min(p_value, float(stats.norm.sf(z)))
    new_tokens = dict(sorted(((t, c) for t, c in cur.items() if t not in ref), key=lambda kv: -kv[1]))
    return TestResult("chi2", float(chi2), float(p_value), dict(zip(labels, resid.tolist())), new_tokens)


# ----------------------------------------------------------------------------- run-level max


def runmax_test(ref_tokens: list[list[str]], cur_tokens: list[list[str]], n_perm: int = 2000,
                rng: np.random.Generator | None = None) -> TestResult:
    """Largest standardized difference in per-run token counts, with a run-level permutation p-value.

    For each token, the mean count per run in the window is compared with the
    reference, divided by its standard error (run-to-run variance pooled over
    both sides). The statistic is the largest squared difference over tokens.
    Because it works on runs, a change confined to some runs (one task type
    taking an extra step) stands out instead of being diluted by the total.

    Attribution: |mean difference| / standard error per token. Tokens never seen
    in the reference are scored by name and listed in ``new_tokens``.
    """
    rng = rng or np.random.default_rng(0)
    C, vocab = _run_counts(ref_tokens, cur_tokens)
    n, m = len(ref_tokens), len(cur_tokens)
    var = C.var(0, ddof=1) if len(C) > 1 else np.zeros(C.shape[1])
    keep = var > 0
    if n == 0 or m == 0 or not keep.any():
        return TestResult("runmax", 0.0, 1.0)
    C, var = C[:, keep], var[keep]
    names = [t for t, k in zip(vocab, keep) if k]
    M = np.vstack([np.r_[np.ones(n), np.zeros(m)], _split_masks(n + m, n, n_perm, rng)])  # row 0: observed
    d = (M @ C) / n - ((1 - M) @ C) / m
    t2 = d ** 2 / (var * (1 / n + 1 / m))
    stat = t2.max(1)
    observed, null = stat[0], stat[1:]
    p_value = (int((null >= observed - 1e-9 * max(1.0, observed)).sum()) + 1) / (n_perm + 1)
    ref_vocab = {t for toks in ref_tokens for t in toks}
    cur = Counter(t for toks in cur_tokens for t in toks)
    new_tokens = dict(sorted(((t, c) for t, c in cur.items() if t not in ref_vocab), key=lambda kv: -kv[1]))
    return TestResult("runmax", float(observed), float(p_value), dict(zip(names, np.sqrt(t2[0]).tolist())), new_tokens)


def chi2_runmax_test(ref_tokens: list[list[str]], cur_tokens: list[list[str]], n_perm: int = 2000,
                     rng: np.random.Generator | None = None) -> TestResult:
    """Chi-square and run-level max together, Bonferroni-combined: p = 2 x the smaller p-value.

    The chi-square on totals is strongest when the whole mix of tool calls
    shifts; the run-level max when a change is confined to some runs. Requiring
    either one at half the level keeps the combination valid without drift.
    Attribution and statistic come from the run-level max.
    """
    rng = rng or np.random.default_rng(0)
    a = chi2_test(ref_tokens, cur_tokens, n_perm=n_perm, rng=rng)
    b = runmax_test(ref_tokens, cur_tokens, n_perm=n_perm, rng=rng)
    return TestResult("chi2+runmax", b.statistic, min(1.0, 2 * min(a.p_value, b.p_value)), b.attribution,
                      a.new_tokens or b.new_tokens)
