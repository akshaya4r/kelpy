"""End-to-end checks that need no model server, GPU or downloads."""

import numpy as np
import pandas as pd
import pytest

from kelpy.adapters.agent import NUMERIC_FEATURES, episodes_to_frame, load_episodes
from kelpy.adapters.openinference import spans_to_episodes
from kelpy.bench.agent.drift import DriftSpec
from kelpy.bench.agent.env import Shop, Task, make_task, score

smolagents = pytest.importorskip("smolagents")


def test_tasks_have_correct_ground_truth():
    import random

    shop = Shop.generate(0)
    rng = random.Random(0)
    for i in range(50):
        t = make_task(shop, rng, f"t{i}")
        assert t.answer
    assert score(Task("x", "k", "", "12.50", "number"), "The total is 12.5 EUR")
    assert not score(Task("x", "k", "", "yes", "yesno"), "yes, no wait, no")


@pytest.mark.parametrize("kind", ["none", "tool_schema", "tool_failure", "input_shift", "model_swap"])
def test_agent_bench_runs_with_scripted_model(tmp_path, kind):
    from kelpy.bench.agent.run import run

    spec = DriftSpec(kind=kind, drift_model_id="fake:b" if kind == "model_swap" else None)
    out = run(tmp_path / f"{kind}.jsonl", spec, n=30, drift_at=15, model_id="fake:a", log_every=0)
    eps = load_episodes(out)
    assert len(eps) == 30
    assert all(e["drift_active"] == (kind != "none" and e["index"] >= 15) for e in eps)
    frame = episodes_to_frame(eps)
    assert frame.groups["metrics"].data.shape == (30, len(NUMERIC_FEATURES))
    # resumable: a second call adds nothing
    run(out, spec, n=30, drift_at=15, model_id="fake:a", log_every=0)
    assert len(load_episodes(out)) == 30


def test_agent_evaluation_catches_schema_change(tmp_path):
    from kelpy.bench.agent.evaluate import evaluate_file
    from kelpy.bench.agent.run import run

    out = run(tmp_path / "s.jsonl", DriftSpec("tool_schema"), n=260, drift_at=200, model_id="fake:a", log_every=0)
    kelpy, _ = evaluate_file(out, ref_size=150, window=50, stride=10)
    assert kelpy.detected and "trajectory" in kelpy.explanation


def test_openinference_spans_to_episodes():
    t = pd.Timestamp("2026-01-01T00:00:00Z")
    s = pd.Timedelta(seconds=1)
    df = pd.DataFrame([
        {"context.trace_id": "t1", "span_kind": "AGENT", "name": "run", "start_time": t, "end_time": t + 5 * s,
         "status_code": "OK", "parent_id": None, "attributes.output.value": "shipped"},
        {"context.trace_id": "t1", "span_kind": "LLM", "name": "llm", "start_time": t, "end_time": t + s,
         "status_code": "OK", "parent_id": "r", "attributes.llm.token_count.prompt": 100,
         "attributes.llm.token_count.completion": 10},
        {"context.trace_id": "t1", "span_kind": "TOOL", "name": "get_order", "start_time": t + s,
         "end_time": t + 2 * s, "status_code": "ERROR", "parent_id": "r", "attributes.tool.name": "get_order"},
    ])
    (ep,) = spans_to_episodes(df)
    assert ep["final_answer"] == "shipped" and ep["duration_s"] == 5.0
    assert [st["tool"] for st in ep["steps"]] == [None, "get_order"]
    assert ep["steps"][1]["error"]


def test_vision_smoke_beats_chance_without_false_alarms():
    from kelpy.bench.vision.digits_smoke import main

    scores = main(n_null=5)
    kelpy = [s for s in scores if s.method == "kelpy"]
    drift = [s for s in kelpy if s.drift_at is not None]
    null = [s for s in kelpy if s.drift_at is None]
    assert sum(s.detected for s in drift) / len(drift) > 0.6
    assert sum(s.false_alarm for s in null) <= 1


def test_failed_tool_calls_keep_the_tool_name(tmp_path):
    from kelpy.adapters.agent import _tokens
    from kelpy.bench.agent.run import repair_tool_names, run

    out = run(tmp_path / "f.jsonl", DriftSpec("tool_failure", failure_rate=0.5), n=40, drift_at=0,
              model_id="fake:a", log_every=0)
    eps = load_episodes(out)
    failed = [s for e in eps for s in e["steps"] if s["error"] and "503" in s["error"]]
    assert failed and all(s["tool"] == "get_order" for s in failed)
    assert any("err:get_order" in _tokens(e) for e in eps)
    # records written before the fix are repaired on load
    for s in failed:
        s["tool"] = None
    assert all(s["tool"] == "get_order" for s in failed if repair_tool_names(eps))


def test_latency_is_reported_but_does_not_alarm():
    """A slower machine changes run time, not behaviour: report it, don't alarm on it."""
    from kelpy.bench.agent.sim import simulate_episodes
    from kelpy.engine import DriftDetector

    rng = np.random.default_rng(5)
    ref, cur = simulate_episodes(200, rng), simulate_episodes(100, rng)
    for e in cur:  # same runs, three times slower
        e["duration_s"] *= 3
        for s in e["steps"]:
            s["duration_s"] *= 3
    frame = episodes_to_frame(ref)
    assert "duration_s" not in frame.groups["metrics"].names and not frame.groups["latency"].alarm
    rep = DriftDetector().fit(frame).test(episodes_to_frame(cur))
    assert not rep.drift and rep.culprit() != "latency"
    assert "latency" in rep.notices() and "also changed (report only): 'latency'" in rep.explain()
