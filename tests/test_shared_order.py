"""Local synthetic controls. No AudioMaze dependency or verification data."""

import json
import numpy as np
import pytest
from export_order import check_audio, CONFIG, decode_pcm
from order_motion import commands, trace
from order_models import integrate, lookup
from order_recovery import decide, scores, evaluate
from run_order import targets

CFG = json.loads(CONFIG.read_text())


def test_mirrors_and_matched_endpoint_shift():
    m = commands(45, 10)
    p = np.stack([trace(c)[-1] for c in m])
    xy, h = integrate(m)
    np.testing.assert_allclose(np.c_[xy, h], p, atol=1e-10)
    np.testing.assert_allclose(p[2:4] * [1, -1, -1], p[4:])
    np.testing.assert_allclose(m[2].sum(0), m[3].sum(0))
    assert np.linalg.norm(xy[2] - xy[3]) == pytest.approx(2 * np.sin(np.pi / 8))
    assert np.allclose(xy[1], [1.5, 0])


def test_score_sign_and_no_motion():
    p = np.array([[[0, 0, 0], [1, 0, np.pi / 2]]])
    np.testing.assert_allclose(
        targets(np.array([[3, 1, 1]]), p), [[[[3, 1], [1, -2]]]], atol=1e-9
    )


def test_lookup_uses_observations_not_index():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 11))
    labels = rng.normal(size=(20, 9, 6, 2))
    m = commands(34, 9)[None]
    expected = lookup(CFG, x, labels, x[:1], m)
    flipped = lookup(CFG, x, labels, x[:1], m[:, ::-1])
    assert np.allclose(expected, flipped[::-1])


def test_unknown_and_failure_rule():
    assert decide(np.array([[2.0, 2.0], [0.5, 0.2]])).tolist() == [2, 1]
    loss = np.tile([[0, 2], [1, 0]], (72, 1, 1))
    r = evaluate(loss, [0, 1], CFG, np.random.default_rng(9))
    assert r["passed"]
    loss[:7, 0] = [3, 1]
    assert not evaluate(loss, [0, 1], CFG, np.random.default_rng(9))["passed"]


def test_binary_ignores_depth_and_lateral_magnitude():
    a = np.random.default_rng(3).normal(size=(2, 7, 24, 2))
    original = scores(a, a, CFG, True, 0.15)
    assert np.allclose(original, scores(a * [-20, 4], a, CFG, True, 0.15))


def test_reject_drift_and_silence(tmp_path):
    (tmp_path / "x").write_bytes(b"x")
    with pytest.raises(ValueError):
        check_audio(tmp_path, {"x": "incorrect"})
    with pytest.raises(ValueError):
        decode_pcm(bytes(24480 * 6), dict(angles_deg=[50]))
