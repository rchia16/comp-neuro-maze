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
