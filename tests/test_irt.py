import numpy as np
import pytest

from itemanalysis.data import generate_exam
from itemanalysis import irt as irtmod
from itemanalysis.irt import fit_2pl, item_information, prob_2pl


def _recovery(result, exam, col):
    t = exam.truth.merge(result.irt_items, on="item", suffixes=("_true", "_est"))
    t = t[~t.item.isin(exam.planted["miskey"])]
    return np.corrcoef(t[f"{col}_true"], t[f"{col}_est"])[0, 1]


def test_prob_at_b_is_half():
    assert prob_2pl(np.array([0.7]), [1.3], [0.7])[0, 0] == pytest.approx(0.5)


def test_prob_monotone_in_theta():
    p = prob_2pl(np.linspace(-3, 3, 50), [1.2], [0.0])[:, 0]
    assert np.all(np.diff(p) > 0)


def test_negative_a_decreasing():
    p = prob_2pl(np.linspace(-3, 3, 50), [-1.0], [0.0])[:, 0]
    assert np.all(np.diff(p) < 0)


def test_item_information_peak_at_b():
    grid = np.linspace(-4, 4, 801)
    info = item_information(grid, [1.5], [1.0])[:, 0]
    assert grid[np.argmax(info)] == pytest.approx(1.0, abs=0.01)
    assert info.max() == pytest.approx(1.5 ** 2 / 4, rel=1e-3)


def test_test_information_is_sum():
    grid = np.linspace(-2, 2, 5)
    a, b = [1.0, 2.0], [0.0, 1.0]
    assert np.allclose(irtmod.test_information(grid, a, b), item_information(grid, a, b).sum(axis=1))


def test_converged(result):
    assert result.irt.converged


def test_recovery_b(result, exam):
    assert _recovery(result, exam, "b") > 0.95


def test_recovery_a(result, exam):
    assert _recovery(result, exam, "a") > 0.85


def test_theta_recovery(result, exam):
    assert np.corrcoef(result.irt.theta, exam.theta)[0, 1] > 0.85


def test_miskey_gets_negative_slope(result, exam):
    irt = result.irt_items.set_index("item")
    for item in exam.planted["miskey"]:
        assert irt.loc[item, "a"] < 0


def test_weak_item_low_slope(result, exam):
    irt = result.irt_items.set_index("item")
    for item in exam.planted["weak"]:
        assert irt.loc[item, "a"] < 0.5


def test_theta_se_positive_and_below_prior(result):
    assert (result.irt.theta_se > 0).all() and (result.irt.theta_se < 1).all()


def test_eap_tracks_raw_score():
    ex = generate_exam(400, 20, seed=5, miskey_items=(), weak_items=(), nfd_items=())
    key = ex.key.key.to_numpy()
    x = (ex.responses.iloc[:, 1:].to_numpy() == key).astype(float)
    res = fit_2pl(x)
    assert np.corrcoef(res.theta, x.sum(1))[0, 1] > 0.95


def test_handles_missing_values():
    ex = generate_exam(300, 12, seed=11, miskey_items=(), weak_items=(), nfd_items=())
    x = np.array([[1.0 if v == k else 0.0 for v, k in zip(row, ex.key.key)] for row in ex.responses.iloc[:, 1:].to_numpy()])
    x[::7, 3] = np.nan
    res = fit_2pl(x)
    assert np.isfinite(res.a).all() and np.isfinite(res.theta).all()


def test_rejects_1d_input():
    with pytest.raises(ValueError):
        fit_2pl(np.ones(10))


def test_loglik_finite(result):
    assert np.isfinite(result.irt.loglik) and result.irt.loglik < 0
