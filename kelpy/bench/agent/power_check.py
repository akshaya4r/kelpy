"""Detection power of tool-call tests at a matched false-alarm rate.

    python -m kelpy.bench.agent.power_check

One check, library defaults: a 200-run reference against a 100-run window
where every run is drifted. Only the tool-call (trajectory) group is tested.

A test that fires too often looks more powerful than it is, so each test is
compared at the same no-drift rate, 0.5% (the tool-call test's level inside a
two-group detector):

- "analytic, matched": the old analytic chi-square p-value, with its threshold
  set to the 0.5% quantile of its own no-drift p-values on tuning seeds
- "permutation": the run-level permutation p-value at its nominal 0.005

Thresholds are chosen on tuning seeds; every reported number uses fresh seeds.
"""

from __future__ import annotations

import argparse
import time
from typing import Callable

import numpy as np
from scipy import stats

from ...adapters.agent import episodes_to_frame
from ...engine import TestResult, chi2_runmax_test, chi2_test, runmax_test
from .null_check import clopper_pearson
from .sim import simulate_episodes

LEVEL = 0.005
REF, WINDOW = 200, 100
DRIFTS = {
    "skip get_product, 30% of orders": dict(skip_rate=0.3),
    "skip get_product, 60% of orders": dict(skip_rate=0.6),
    "skip get_product, all orders": dict(skip_rate=1.0),
    "repeat last call, 10% -> 15% of runs": dict(repeat_rate=0.15),
    "repeat last call, 10% -> 20% of runs": dict(repeat_rate=0.2),
    "repeat last call, 10% -> 30% of runs": dict(repeat_rate=0.3),
}


def analytic_p(ref, cur) -> float:
    """The p-value chi2_test returned before run-level permutations (same table)."""
    r = chi2_test(ref, cur, n_perm=1)
    return float(stats.chi2.sf(r.statistic, len(r.attribution) - 1)) if r.statistic else 1.0


def permutation_p(ref, cur, rng) -> float:
    return chi2_test(ref, cur, rng=rng).p_value


# ----------------------------------------------------------------------------- run-level candidates
# Each run is one vector of token counts; p-values come from reassigning whole
# runs, so every candidate is valid without drift, whatever it measures.


def _counts(ref, cur) -> tuple[np.ndarray, int]:
    vocab = sorted({t for toks in list(ref) + list(cur) for t in toks})
    col = {t: j for j, t in enumerate(vocab)}
    C = np.zeros((len(ref) + len(cur), len(vocab)))
    for i, toks in enumerate(list(ref) + list(cur)):
        for t in toks:
            C[i, col[t]] += 1
    return C, len(ref)


def _masks(N: int, n: int, B: int, rng) -> np.ndarray:
    """Row 0 is the observed split; rows 1..B are random reassignments of runs."""
    M = np.zeros((B + 1, N))
    M[0, :n] = 1
    order = np.argsort(rng.random((B, N)), axis=1)
    np.put_along_axis(M[1:], order[:, :n], 1.0, axis=1)
    return M


def _perm_p(stat: np.ndarray) -> float:
    obs, null = stat[0], stat[1:]
    return (int((null >= obs - 1e-9 * max(1.0, abs(obs))).sum()) + 1) / (len(null) + 1)


def _mean_diff_t2(C, M, n):
    m = len(C) - n
    var = C.var(0, ddof=1)  # pooled over all runs: the same for every split
    keep = var > 0
    C, var = C[:, keep], var[keep]
    d = (M @ C) / n - ((1 - M) @ C) / m
    return d ** 2 / (var * (1 / n + 1 / m))


def meandiff_sum_p(ref, cur, rng, B=2000) -> float:
    C, n = _counts(ref, cur)
    return _perm_p(_mean_diff_t2(C, _masks(len(C), n, B, rng), n).sum(1))


def meandiff_max_p(ref, cur, rng, B=2000) -> float:
    C, n = _counts(ref, cur)
    return _perm_p(_mean_diff_t2(C, _masks(len(C), n, B, rng), n).max(1))


def mmd_runs_p(ref, cur, rng, B=2000) -> float:
    C, n = _counts(ref, cur)
    N, m = len(C), len(C) - n
    sq = (C * C).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * C @ C.T, 0)
    med = np.median(D[np.triu_indices(N, 1)])
    K = np.exp(-D / (med if med > 0 else 1.0))
    M = _masks(N, n, B, rng)
    MK = M @ K
    s_all, rows = K.sum(), K.sum(1)
    kxx = (MK * M).sum(1) - n  # diagonal of an RBF kernel is 1
    kxy = M @ rows - (MK * M).sum(1)  # sum over x in ref, y in cur
    kyy = s_all - 2 * (M @ rows) + (MK * M).sum(1) - m
    stat = kxx / (n * (n - 1)) + kyy / (m * (m - 1)) - 2 * kxy / (n * m)
    return _perm_p(stat)


# The two finalists now live in the engine (runmax_test, chi2_runmax_test).
def max_test(ref, cur, rng=None, B=2000) -> TestResult:
    return runmax_test(ref, cur, n_perm=B, rng=rng)


def combined_test(ref, cur, rng=None, B=2000) -> TestResult:
    return chi2_runmax_test(ref, cur, n_perm=B, rng=rng)


def _traj(n, rng, **drift):
    return episodes_to_frame(simulate_episodes(n, rng, **drift)).groups["trajectory"].data


def _pvalues(fn: Callable, draws: int, seed0: int, drift: dict | None) -> np.ndarray:
    out = np.empty(draws)
    for i in range(draws):
        rng = np.random.default_rng(seed0 + i)
        ref, cur = _traj(REF, rng), _traj(WINDOW, rng, **(drift or {}))
        out[i] = fn(ref, cur, rng)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tune-draws", type=int, default=4000)
    p.add_argument("--null-draws", type=int, default=2000)
    p.add_argument("--draws", type=int, default=300, help="drifted draws per condition")
    p.add_argument("--confirm", action="store_true",
                   help="fresh seeds, the two finalists, and drifts not used to choose them")
    a = p.parse_args(argv)
    t = time.time()
    TUNE, REPORT = 1_000_000, 2_000_000  # disjoint seed ranges
    if a.confirm:
        return confirm(a.null_draws, a.draws, seed0=3_000_000)

    tests = {"analytic, matched": lambda r, c, rng: analytic_p(r, c), "permutation": permutation_p,
             "mean diff, sum": meandiff_sum_p, "mean diff, max": meandiff_max_p, "MMD on runs": mmd_runs_p}
    tune = _pvalues(tests["analytic, matched"], a.tune_draws, TUNE, None)
    thresholds = {t: LEVEL for t in tests}
    thresholds["analytic, matched"] = float(np.quantile(tune, LEVEL))
    print(f"analytic threshold for {LEVEL:.1%} no-drift rate on {a.tune_draws} tuning draws: "
          f"p < {thresholds['analytic, matched']:.3g} (nominal would be {LEVEL})")
    print(f"analytic at nominal {LEVEL}, tuning draws: fires on {(tune < LEVEL).mean():.1%}\n")

    def cell(pv, thr):
        k, n = int((pv < thr).sum()), len(pv)
        lo, hi = clopper_pearson(k, n)
        return f"{k}/{n} = {k / n:.1%} ({lo:.0%}-{hi:.0%})"

    rows = [("no drift (fresh seeds)", None, a.null_draws)] + [(k, v, a.draws) for k, v in DRIFTS.items()]
    print(f"| condition | {' | '.join(tests)} |")
    print("|---|" + "---|" * len(tests))
    for i, (name, drift, n) in enumerate(rows):
        seed0 = REPORT + 100_000 * i
        cells = [cell(_pvalues(fn, n, seed0, drift), thresholds[t]) for t, fn in tests.items()]
        print(f"| {name} | {' | '.join(cells)} |", flush=True)
    print(f"\n({time.time() - t:.0f}s; cells: share of checks firing, 95% CI)")


CONFIRM_DRIFTS = {
    "skip get_product, 30% of orders": dict(skip_rate=0.3),
    "skip get_product, all orders": dict(skip_rate=1.0),
    "repeat last call, 10% -> 30% of runs": dict(repeat_rate=0.3),
    "new: extra find_customer, 20% of tier runs": dict(extra_lookup_rate=0.2),
    "new: extra find_customer, 50% of tier runs": dict(extra_lookup_rate=0.5),
}


def confirm(null_draws: int, draws: int, seed0: int) -> None:
    t = time.time()
    tests = {"current (chi2, permutation)": permutation_p, "run-level max": lambda r, c, g: max_test(r, c, g).p_value,
             "chi2 + max": lambda r, c, g: combined_test(r, c, g).p_value}
    print(f"| condition | {' | '.join(tests)} |")
    print("|---|" + "---|" * len(tests))
    rows = [("no drift", None, null_draws)] + [(k, v, draws) for k, v in CONFIRM_DRIFTS.items()]
    for i, (name, drift, n) in enumerate(rows):
        cells = []
        for fn in tests.values():
            pv = _pvalues(fn, n, seed0 + 100_000 * i, drift)
            k = int((pv < LEVEL).sum())
            lo, hi = clopper_pearson(k, n)
            cells.append(f"{k}/{n} = {k / n:.1%} ({lo:.1%}-{hi:.1%})")
        print(f"| {name} | {' | '.join(cells)} |", flush=True)
    print(f"\n({time.time() - t:.0f}s; seeds from {seed0}, not used before)")


if __name__ == "__main__":
    main()
