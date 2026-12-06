"""Controlled drift injections for the agent bench.

Each injection changes exactly one thing at a known episode, mirroring a
real-world cause of agent drift:

- none:          control condition, nothing changes (measures false alarms)
- model_swap:    provider swaps or updates the model behind the same endpoint
- prompt_edit:   someone edits the system instructions
- tool_schema:   an API team changes a tool's parameter name and description
- tool_failure:  a downstream service starts failing intermittently
- input_shift:   users start asking different things, in another language
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .env import BASE_MIX, ToolSpec

KINDS = ("none", "model_swap", "prompt_edit", "tool_schema", "tool_failure", "input_shift")

BASE_INSTRUCTIONS = (
    "You are a customer-support agent for an online shop. Use the tools to look up facts; "
    "never guess ids, prices or statuses. Give a short, direct final answer."
)


@dataclass
class Condition:
    """Everything that defines how one episode runs."""

    model_id: str
    instructions: str = BASE_INSTRUCTIONS
    mix: dict[str, float] = field(default_factory=lambda: dict(BASE_MIX))
    lang: str = "en"
    schema_change: bool = False
    failure_rate: float = 0.0
    failure_tool: str = "get_order"


@dataclass
class DriftSpec:
    kind: str = "none"
    drift_model_id: str | None = None  # model_swap
    prompt_addition: str = "Always explain your reasoning step by step in the final answer."  # prompt_edit
    failure_rate: float = 0.3  # tool_failure
    failure_tool: str = "get_order"

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown drift kind {self.kind!r}; choose from {KINDS}")
        if self.kind == "model_swap" and not self.drift_model_id:
            raise ValueError("model_swap needs drift_model_id")

    def apply(self, base: Condition) -> Condition:
        c = Condition(**{**base.__dict__, "mix": dict(base.mix)})
        if self.kind == "model_swap":
            c.model_id = self.drift_model_id
        elif self.kind == "prompt_edit":
            c.instructions = base.instructions + " " + self.prompt_addition
        elif self.kind == "tool_schema":
            c.schema_change = True
        elif self.kind == "tool_failure":
            c.failure_rate, c.failure_tool = self.failure_rate, self.failure_tool
        elif self.kind == "input_shift":
            c.lang = "de"
            c.mix = {"status": 0.1, "tier": 0.1, "in_stock": 0.2, "count_orders": 0.2, "total_spent": 0.4}
        return c


class ServiceUnavailable(RuntimeError):
    pass


def apply_tool_changes(specs: list[ToolSpec], cond: Condition, rng: random.Random) -> list[ToolSpec]:
    out = []
    for spec in specs:
        if cond.schema_change and spec.name == "get_order":
            # Renamed parameter + vaguer description, as after an API version bump.
            fn = spec.fn
            spec = ToolSpec(
                "get_order",
                "Retrieve an order record (v2 API).",
                {"ref": {"type": "string", "description": "Order reference"}},
                lambda ref, _fn=fn: _fn(ref),
            )
        if cond.failure_rate > 0 and spec.name == cond.failure_tool:
            fn = spec.fn

            def flaky(*args, _fn=fn, **kwargs):
                if rng.random() < cond.failure_rate:
                    raise ServiceUnavailable("503 Service Unavailable: upstream timeout, please retry")
                return _fn(*args, **kwargs)

            spec = ToolSpec(spec.name, spec.description, spec.inputs, flaky)
        out.append(spec)
    return out
