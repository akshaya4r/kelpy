import numpy as np
import pytest

from kelpy import DriftDetector, FeatureFrame, Group, StreamMonitor
from kelpy.engine import chi2_test, ks_test, mmd_test


def make_frame(rng, n, shift=0.0, p_c=0.2):
    emb = rng.normal(size=(n, 16))
    emb[:, :4] += shift
    num = rng.normal(size=(n, 2))
    toks = [["a>b"] if rng.random() > p_c else ["a>c"] for _ in range(n)]
    return FeatureFrame({
        "emb": Group("embedding", emb),
        "num": Group("numeric", num, ["x", "y"]),
        "tok": Group("categorical", toks),
    })


def test_frame_take_and_concat():
    rng = np.random.default_rng(0)
    f = make_frame(rng, 10)
    g = FeatureFrame.concat([f.slice(0, 4), f.slice(4, 10)])
    assert len(g) == 10
    assert np.allclose(g.groups["emb"].data, f.groups["emb"].data)
    assert g.groups["tok"].data == f.groups["tok"].data


def test_frame_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        FeatureFrame({"a": Group("numeric", np.zeros((3, 1))), "b": Group("numeric", np.zeros((4, 1)))})


def test_mmd_detects_shift_and_not_null():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 8))
    assert mmd_test(X, rng.normal(size=(150, 8)) + 1.0, n_perm=100, rng=rng).p_value < 0.01
    assert mmd_test(X, rng.normal(size=(150, 8)), n_perm=100, rng=rng).p_value > 0.01


def test_ks_attributes_the_right_feature():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    Y = rng.normal(size=(200, 3))
    Y[:, 1] += 1.0
    r = ks_test(X, Y, ["a", "b", "c"])
    assert r.p_value < 0.01 and r.top(1)[0][0] == "b"


def test_chi2_flags_new_tokens():
    ref = [["a>b"]] * 100
    cur = [["a>b"]] * 70 + [["a>z"]] * 30
    r = chi2_test(ref, cur)
    assert r.p_value < 1e-6 and r.top(1)[0][0] == "<new>"


def test_detector_detects_each_group():
    rng = np.random.default_rng(3)
    det = DriftDetector(n_perm=100).fit(make_frame(rng, 200))
    assert det.test(make_frame(rng, 100, shift=1.0)).culprit() == "emb"
    assert det.test(make_frame(rng, 100, p_c=0.6)).culprit() == "tok"


def test_monitor_false_alarm_rate_is_low():
    alarms = 0
    for s in range(15):
        rng = np.random.default_rng(100 + s)
        res = StreamMonitor(DriftDetector(n_perm=100, seed=s), ref_size=150, window=50, stride=25).run(make_frame(rng, 500))
        alarms += res.alarmed
    assert alarms <= 2


def test_monitor_catches_drift_after_onset():
    rng = np.random.default_rng(4)
    stream = FeatureFrame.concat([make_frame(rng, 250), make_frame(rng, 150, shift=1.0)])
    res = StreamMonitor(DriftDetector(n_perm=100), ref_size=150, window=50, stride=10).run(stream)
    assert res.alarmed and res.alarm_index > 250


def test_explanation_names_new_tokens():
    det = DriftDetector().fit(FeatureFrame({"tok": Group("categorical", [["a>b"], ["a>c"]] * 100)}))
    rep = det.test(FeatureFrame({"tok": Group("categorical", [["a>b"]] * 30 + [["a>b", "err:get_order"]] * 20)}))
    assert rep.drift and "err:get_order x20" in rep.explain()


def test_scoring_requires_every_alarm_check_to_include_drift():
    from kelpy.bench.evaluate import _score

    # tool_failure on 7 December: checks at 250 (episodes 200-249, all pre-drift) and 260
    early = _score("kelpy", "tool_failure", 250, alarm_at=260, streak_start=250)
    assert early.false_alarm and not early.detected and early.delay is None
    valid = _score("kelpy", "tool_failure", 250, alarm_at=290, streak_start=280)
    assert valid.detected and valid.delay == 40


def test_monitor_records_streak_start():
    rng = np.random.default_rng(4)
    stream = FeatureFrame.concat([make_frame(rng, 250), make_frame(rng, 150, shift=1.0)])
    res = StreamMonitor(DriftDetector(n_perm=100), ref_size=150, window=50, stride=10, patience=2).run(stream)
    assert res.streak_start == res.alarm_index - 10
