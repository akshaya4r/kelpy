"""Evaluate Kelpy vs the dashboard baseline on agent-bench runs.

    python -m kelpy.bench.agent.evaluate runs/*.jsonl --out results/agent

Kelpy sees only label-free signals (metrics, trajectory shape, optionally the
answer text). The dashboard additionally gets the success rate, i.e. it is
allowed to use eval scores that many production teams don't have.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ...adapters.agent import episodes_to_frame, load_episodes
from ..evaluate import run_dashboard, run_kelpy, summary_table, to_rows
from .run import repair_tool_names

DASHBOARD_METRICS = ["success", "duration_s", "total_tokens", "n_errors"]


def dashboard_matrix(episodes: list[dict]) -> np.ndarray:
    rows = []
    for e in episodes:
        steps = e.get("steps", [])
        rows.append([
            float(bool(e.get("success"))),
            float(e.get("duration_s") or 0.0),
            float(sum((s.get("input_tokens") or 0) + (s.get("output_tokens") or 0) for s in steps)),
            float(sum(1 for s in steps if s.get("error"))),
        ])
    return np.array(rows)


def evaluate_file(path: Path, text_embeddings: bool = False, **monitor_kwargs):
    eps = repair_tool_names(sorted(load_episodes(path), key=lambda e: e.get("index", 0)))
    kind = eps[0].get("drift_kind", path.stem)
    drift_at = eps[0].get("drift_at")
    embed = None
    if text_embeddings:
        from ...adapters.agent import sentence_transformer_embedder

        embed = sentence_transformer_embedder()
    frame = episodes_to_frame(eps, embed_fn=embed)
    return [
        run_kelpy(frame, drift_at, kind, **monitor_kwargs),
        run_dashboard(dashboard_matrix(eps), DASHBOARD_METRICS, drift_at, kind,
                      **{k: v for k, v in monitor_kwargs.items() if k in ("ref_size", "window", "stride", "patience")}),
    ]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/agent"))
    p.add_argument("--text-embeddings", action="store_true", help="add an answer-text embedding group (sentence-transformers)")
    p.add_argument("--ref-size", type=int, default=150)
    p.add_argument("--window", type=int, default=50)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    a = p.parse_args(argv)
    kw = dict(ref_size=a.ref_size, window=a.window, stride=a.stride, patience=a.patience)

    scores = [s for f in a.files for s in evaluate_file(f, a.text_embeddings, **kw)]
    a.out.mkdir(parents=True, exist_ok=True)
    rows = to_rows(scores)
    with (a.out / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = summary_table(scores)
    (a.out / "summary.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
