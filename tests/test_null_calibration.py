"""No-drift calibration: the tool-call test must not fire more often than its level.

Runs are simulated with task-structured tool calls (see kelpy.bench.agent.sim):
tokens within a run are correlated, runs are independent, and nothing drifts.
A valid test at level alpha fires on at most alpha of the checks.
"""

import numpy as np
import pytest
from scipy import stats

from kelpy.adapters.agent import episodes_to_frame
from kelpy.bench.agent.sim import simulate_episodes
from kelpy.engine import chi2_test

ALPHA = 0.01
N_DRAWS = 400
REF, WINDOW = 150, 50  # agent-bench settings


def _trajectory(n, rng):
    return episodes_to_frame(simulate_episodes(n, rng)).groups["trajectory"].data


@pytest.mark.xfail(strict=True, reason="analytic chi-square p-value treats tokens from one run as independent")
def test_tool_call_test_is_calibrated_without_drift():
    rng = np.random.default_rng(2026)
    fires = sum(chi2_test(_trajectory(REF, rng), _trajectory(WINDOW, rng)).p_value < ALPHA for _ in range(N_DRAWS))
    # Largest count a test that fires at exactly ALPHA reaches in 99.9% of repeats.
    limit = int(stats.binom.ppf(0.999, N_DRAWS, ALPHA))
    assert fires <= limit, f"fired on {fires}/{N_DRAWS} no-drift checks ({fires / N_DRAWS:.1%}), limit {limit}"
