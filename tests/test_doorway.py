import json
from pathlib import Path
import numpy as np
import pytest
from doorway_trials import generate, validate
from doorway_baselines import inputs, interventions
from doorway_reference import references, posterior, propagate
from analyse_doorway import metrics, balanced
from run_doorway import independent


@pytest.fixture
def data():
    c = json.loads(Path("config/doorway_v01.json").read_text())
    c["parents"] = dict(train=2, curve=2, combination=2)
    return c, generate(c, 150)


def test_pairs(data):
    c, b = data
    validate(b, c)
    assert np.array_equal(generate(c, 150)["x"], b["x"])
    for name in [
        "anchor",
        "window",
        "gru",
        "sensory",
        "motion",
        "current",
        "mask",
    ]:
        v = inputs(b["x"], name).numpy()
        a = v[b["k"] == 2]
        assert np.array_equal(a[::2, -1], a[1::2, -1])
    b["x"][1, -1, -1] += 1
    with pytest.raises(AssertionError):
        validate(b, c)


def test_clean(data):
    c, _ = data
    c["motion_sd"] = [0] * 3
    b = generate(c, 150, 0)
    assert independent(b, c)
    ref = references(b["x"], c)
    ids = b["k"] != 7
    for key in ["geometry", "bayes"]:
        np.testing.assert_allclose(ref[key][ids], b["y"][ids], atol=1e-5)
    assert np.allclose(ref["geometry"][~ids, 1], 0)


def test_interventions(data):
    c, b = data
    v = dict(interventions(b["x"], b, 4))
    a = v["removed"][b["k"] == 2]
    assert np.array_equal(a[::2], a[1::2])
    assert np.array_equal(v["reverse_motion"][:, :, :42], b["x"][:, :, :42])
    assert np.array_equal(v["decoy"][:, :, 21:], b["x"][:, :, 21:])
    assert np.array_equal(v["shuffle"][:, -1], b["x"][:, -1])


def test_posterior_and_frame():
    np.testing.assert_allclose(
        posterior(np.log([[1, 3], [1, 1]])), [[0.25, 0.75], [0.5, 0.5]]
    )
    m = np.array([[[0, 0, 0], [1, 0, np.pi / 2]]])
    np.testing.assert_allclose(
        propagate(np.array([[2, 0]]), m, np.array([0])), [[0, -1]], atol=1e-9
    )
    y = np.array([[-1, 0.001], [-1, -0.001]])
    assert metrics(y, y[::-1])[1].max() < 0.003
    assert balanced(y, np.zeros_like(y)) == 0.5
    assert np.isnan(metrics(y, np.zeros_like(y))[1]).all()


def test_single_view_isolation(data):
    c, b = data
    v = b["x"].copy()
    original = references(v, c)
    ids = np.arange(len(v))
    anchor = np.where(b["k"] == 1, v.shape[1] - 1, b["anchor"])
    v[ids, anchor - 1, :21] *= 0.75
    changed = references(v, c)
    for key in ["held", "last_motion"]:
        np.testing.assert_array_equal(original[key], changed[key])
    partial = b["k"] == 6
    for key in ["first", "last_motion"]:
        assert len(np.unique(original[key][partial][:4], axis=0)) == 2
    assert len(np.unique(original["geometry"][partial][:4], axis=0)) == 4


def test_schedule_and_noise(data):
    c, b = data
    for v, k, j in zip(b["x"], b["k"], b["anchor"]):
        expected = [] if k == 7 else ([-2, -1] if k == 1 else [j - 1, j])
        mask = np.zeros(len(v), bool)
        mask[expected] = True
        assert np.array_equal(mask, v[:, 21:42].any(1))
        assert not v[0, -3:].any()
    assert np.array_equal(b["x"][b["k"] == 7][::2], b["x"][b["k"] == 7][1::2])


def test_paired_kinematics_and_inputs(data):
    from doorway_paired import probes
    from doorway_trials import SCALE

    c, _ = data
    b = generate(c, 151, 0)
    for dose in (1.0, 0.5):
        q = probes(b, c, dose)
        assert "train" not in q["split"]
        assert np.all(q["shift"][::2] == -q["shift"][1::2])
        assert np.array_equal(q["x"][::2, :, :42], q["x"][1::2, :, :42])
        assert np.array_equal(q["x"][::2, -1], q["x"][1::2, -1])
        v = b["y"][q["anchor_row"]].copy()
        for frame in q["x"].transpose(1, 0, 2):
            f, l, a = (frame[:, -3:] * SCALE).T
            u, w = v[:, 0] - f, v[:, 1] - l
            v = np.column_stack(
                [u * np.cos(a) + w * np.sin(a), w * np.cos(a) - u * np.sin(a)]
            )
        np.testing.assert_allclose(v, q["y"], atol=1e-6)


def test_signed_features_use_only_responses():
    from doorway_paired import features

    r = np.zeros((1, 1, 1, 2, 2, 2))
    r[0, 0, 0, :, :, 1] = [[-0.7, -1.3], [1.3, 0.7]]
    assert np.allclose(features(r, None, True), [0.3, 1])
    assert np.allclose(features(r[:, :, :, :, ::-1], None, True), [-0.3, 1])
    assert np.allclose(features(r + 4, None, True), [0.3, 1])


def test_recovery_does_not_pass_identical_strategies():
    from doorway_paired import classify

    f = np.zeros((16, 4, 6))
    result = classify(
        f,
        np.arange(16) < 4,
        dict(bootstrap=100, recall=0.75),
        np.random.default_rng(1),
    )
    assert result["decision"] == "REVISE"
