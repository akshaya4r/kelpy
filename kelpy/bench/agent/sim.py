"""Simulated agent episodes whose tool calls follow the task.

Real agents run a near-fixed tool sequence per task type, and some tasks repeat
a sub-sequence a variable number of times (one lookup per order). Tool-call
tokens from one run therefore come in correlated bundles, which is the hard
case for any test that treats every token as independent.

Episodes use the schema in ``kelpy.adapters.agent``, so they go through the same
adapter as real runs. No model server is needed.
"""

from __future__ import annotations

import numpy as np

# Mirrors the shop bench: tool sequence per task type, and the base task mix.
TASKS = {
    "status": ["get_order"],
    "tier": ["get_order", "get_customer"],
    "in_stock": ["get_order", "check_stock"],
    "count_orders": ["find_customer", "list_orders"],
    "total_spent": ["find_customer", "list_orders"],  # + one (get_order, get_product) per order, then calculator
}
MIX = {"status": 0.3, "tier": 0.2, "in_stock": 0.2, "count_orders": 0.2, "total_spent": 0.1}


def _tools(kind: str, rng: np.random.Generator, skip_rate: float, repeat_rate: float,
           extra_lookup_rate: float) -> list[str]:
    tools = list(TASKS[kind])
    if kind == "tier" and extra_lookup_rate and rng.random() < extra_lookup_rate:
        tools.insert(1, "find_customer")  # drift option: an extra, unneeded lookup
    if kind == "total_spent":
        for _ in range(int(rng.integers(1, 7))):
            tools.append("get_order")
            if rng.random() >= skip_rate:  # drift option: the agent skips the price lookup
                tools.append("get_product")
        tools.append("calculator")
    if rng.random() < repeat_rate:  # an occasional redundant repeat of the last call
        tools.append(tools[-1])
    return tools


def simulate_episodes(n: int, rng: np.random.Generator, mix: dict[str, float] = MIX,
                      skip_rate: float = 0.0, error_rate: float = 0.05, repeat_rate: float = 0.1,
                      extra_lookup_rate: float = 0.0) -> list[dict]:
    """``n`` independent episodes. With the defaults there is no drift.

    ``skip_rate`` > 0 makes the agent skip ``get_product`` for that share of the
    orders in ``total_spent`` runs (a behaviour change on longer runs only).
    ``repeat_rate`` above its default 0.1 makes redundant repeated calls more
    common in every task type. ``extra_lookup_rate`` > 0 adds an unneeded
    ``find_customer`` call to that share of ``tier`` runs.
    """
    kinds, weights = list(mix), np.array(list(mix.values()), float)
    episodes = []
    for i in range(n):
        kind = kinds[rng.choice(len(kinds), p=weights / weights.sum())]
        steps = []
        for tool in _tools(kind, rng, skip_rate, repeat_rate, extra_lookup_rate):
            if rng.random() < error_rate:  # a model step that failed to produce a tool call
                steps.append(_step(None, "Error while parsing tool call from model output", rng, len(steps)))
            steps.append(_step(tool, None, rng, len(steps)))
        steps.append(_step(None, None, rng, len(steps)))  # final answer step
        episodes.append({
            "episode_id": f"sim-{i:05d}",
            "timestamp": float(i),
            "final_answer": "x" * int(rng.integers(10, 80)),
            "duration_s": float(sum(s["duration_s"] for s in steps)),
            "steps": steps,
            "task_kind": kind,
        })
    return episodes


def _step(tool: str | None, error: str | None, rng: np.random.Generator, k: int) -> dict:
    return {"tool": tool, "arguments": {}, "error": error, "duration_s": float(rng.gamma(2.0, 0.5)),
            "input_tokens": int(800 + 250 * k + rng.integers(0, 100)), "output_tokens": int(rng.integers(15, 40))}
