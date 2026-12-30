"""No-drift calibration: the tool-call test must not fire more often than its level.

Runs are simulated with task-structured tool calls (see kelpy.bench.agent.sim):
tokens within a run are correlated, runs are independent, and nothing drifts.
A valid test at level alpha fires on at most alpha of the checks.
"""

import numpy as np
from scipy import stats

from kelpy.adapters.agent import episodes_to_frame
from kelpy.bench.agent.sim import simulate_episodes
from kelpy.engine import chi2_test

ALPHA = 0.01
N_DRAWS = 400
REF, WINDOW = 150, 50  # agent-bench settings


def _trajectory(n, rng):
    return episodes_to_frame(simulate_episodes(n, rng)).groups["trajectory"].data


def test_tool_call_test_is_calibrated_without_drift():
    rng = np.random.default_rng(2026)
    fires = sum(chi2_test(_trajectory(REF, rng), _trajectory(WINDOW, rng)).p_value < ALPHA for _ in range(N_DRAWS))
    # Largest count a test that fires at exactly ALPHA reaches in 99.9% of repeats.
    limit = int(stats.binom.ppf(0.999, N_DRAWS, ALPHA))
    assert fires <= limit, f"fired on {fires}/{N_DRAWS} no-drift checks ({fires / N_DRAWS:.1%}), limit {limit}"


def test_default_tool_call_test_is_calibrated_without_drift():
    from kelpy.engine import chi2_runmax_test

    rng = np.random.default_rng(2027)
    fires = sum(
        chi2_runmax_test(_trajectory(REF, rng), _trajectory(WINDOW, rng)).p_value < ALPHA for _ in range(N_DRAWS)
    )
    limit = int(stats.binom.ppf(0.999, N_DRAWS, ALPHA))
    assert fires <= limit, f"fired on {fires}/{N_DRAWS} no-drift checks ({fires / N_DRAWS:.1%}), limit {limit}"


def test_default_tool_call_test_catches_a_drift_confined_to_some_runs():
    """One task type takes an extra find_customer step in half its runs.

    Token totals barely move, so the chi-square alone rarely sees it
    (17.7% of checks in power_check --confirm); the run-level max does (83%)."""
    from kelpy.engine import chi2_runmax_test

    rng = np.random.default_rng(2028)
    draws, level = 40, 0.005  # level of the tool-call group inside a two-group detector
    chi2 = both = 0
    for _ in range(draws):
        ref = _trajectory(200, rng)
        cur = episodes_to_frame(simulate_episodes(100, rng, extra_lookup_rate=0.5)).groups["trajectory"].data
        chi2 += chi2_test(ref, cur, rng=rng).p_value < level
        both += chi2_runmax_test(ref, cur, rng=rng).p_value < level
    assert both >= draws // 2 and both >= 2 * chi2, f"chi2+runmax {both}/{draws}, chi2 alone {chi2}/{draws}"
