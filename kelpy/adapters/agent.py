"""Agent traces -> FeatureFrame.

Kelpy works on a small, normalized episode schema (one dict per agent run), so it
doesn't depend on any one tracing vendor. Converters from vendor formats (e.g.
OpenInference spans exported from Phoenix) live in ``openinference.py``.

Episode schema (extra keys are ignored)::

    {
      "episode_id": str,
      "timestamp": float,               # unix seconds, start of the run
      "final_answer": str,
      "duration_s": float,
      "steps": [
        {"tool": str | None,            # None = model step without a tool call
         "arguments": dict,
         "error": str | None,
         "duration_s": float,
         "input_tokens": int,
         "output_tokens": int},
        ...
      ],
      # optional labels, used by benchmarks and the dashboard baseline only,
      # never by Kelpy itself (Kelpy is label-free):
      "success": bool, "drift_active": bool, "condition": str
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..engine.frame import FeatureFrame, Group

NUMERIC_FEATURES = [
    "n_steps",
    "n_tool_calls",
    "n_errors",
    "n_unique_tools",
    "n_repeated_calls",  # same tool twice in a row: retries / loops
    "input_tokens",
    "output_tokens",
    "answer_chars",
]
# Wall-clock time depends on the machine and backends as much as on the agent, so it
# is its own report-only group: tested and shown with every check, but it never
# raises an alarm by itself (a slow machine is not a changed agent).
LATENCY_FEATURES = ["duration_s"]


def load_episodes(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _numeric(ep: dict) -> list[float]:
    steps = ep.get("steps", [])
    tools = [s.get("tool") for s in steps if s.get("tool")]
    repeated = sum(1 for a, b in zip(tools, tools[1:]) if a == b)
    return [
        len(steps),
        len(tools),
        sum(1 for s in steps if s.get("error")),
        len(set(tools)),
        repeated,
        sum(s.get("input_tokens") or 0 for s in steps),
        sum(s.get("output_tokens") or 0 for s in steps),
        len(ep.get("final_answer") or ""),
    ]


def _latency(ep: dict) -> list[float]:
    steps = ep.get("steps", [])
    return [float(ep.get("duration_s") or sum(s.get("duration_s") or 0 for s in steps))]


def _tokens(ep: dict) -> list[str]:
    """Tool-call bigrams plus error markers: the 'shape' of a trajectory."""
    seq = ["<start>"] + [s.get("tool") for s in ep.get("steps", []) if s.get("tool")] + ["<end>"]
    toks = [f"{a}>{b}" for a, b in zip(seq, seq[1:])]
    toks += [f"err:{s.get('tool') or 'model'}" for s in ep.get("steps", []) if s.get("error")]
    return toks


def episodes_to_frame(
    episodes: Sequence[dict],
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> FeatureFrame:
    """Build a FeatureFrame with groups ``metrics`` (numeric), ``latency``
    (numeric, wall-clock duration, report-only), ``trajectory`` (categorical) and, if
    ``embed_fn`` is given, ``answer`` (embedding of the final answers, e.g.
    from sentence-transformers)."""
    groups = {
        "metrics": Group("numeric", np.array([_numeric(e) for e in episodes], dtype=float), list(NUMERIC_FEATURES)),
        "latency": Group("numeric", np.array([_latency(e) for e in episodes], dtype=float), list(LATENCY_FEATURES),
                         alarm=False),
        "trajectory": Group("categorical", [_tokens(e) for e in episodes]),
    }
    if embed_fn is not None:
        groups["answer"] = Group("embedding", embed_fn([e.get("final_answer") or "" for e in episodes]))
    ts = [float(e.get("timestamp", i)) for i, e in enumerate(episodes)]
    return FeatureFrame(groups, ts)


def sentence_transformer_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Callable[[list[str]], np.ndarray]:
    """Optional text embedder (pip install 'kelpy[text]')."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: np.asarray(model.encode(texts, batch_size=64, show_progress_bar=False))


def labels(episodes: Iterable[dict], key: str) -> np.ndarray:
    return np.array([e.get(key) for e in episodes])
