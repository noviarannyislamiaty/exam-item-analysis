import numpy as np
import pandas as pd
import pytest
from scipy import stats

from itemanalysis.ctt import (alpha_if_deleted, cronbach_alpha, ctt_item_stats, group_masks,
                              kr20, point_biserial, score_responses)

# Hand-computed example: 5 students x 4 items
SMALL = np.array([
    [1, 1, 1, 1],
    [1, 1, 1, 0],
    [1, 1, 0, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 0],
])
# p = [.8,.6,.4,.2]; sum pq = .16+.24+.24+.16 = .80
# totals = 4,3,2,1,0 -> population variance = 2.0
# KR-20 = 4/3 * (1 - .8/2) = 0.8


def test_kr20_hand_example():
    assert kr20(SMALL) == pytest.approx(0.8)


def test_alpha_equals_kr20_for_binary():
    assert cronbach_alpha(SMALL) == pytest.approx(kr20(SMALL))


def test_alpha_hand_example_polytomous():
    x = np.array([[2, 3], [4, 5], [6, 7]])
    # item vars 8/3 each, total var of (5,9,13) = 32/3 -> alpha = 2*(1-16/32)=1.0
    assert cronbach_alpha(x) == pytest.approx(1.0)


def test_kr20_requires_two_items():
    with pytest.raises(ValueError):
        kr20(np.ones((5, 1)))


def test_kr20_zero_variance_nan():
    assert np.isnan(kr20(np.ones((4, 3))))


def test_alpha_if_deleted_matches_manual():
    aid = alpha_if_deleted(SMALL)
    assert aid[0] == pytest.approx(cronbach_alpha(SMALL[:, 1:]))
    assert len(aid) == 4


def test_point_biserial_matches_scipy():
    rng = np.random.default_rng(0)
    item = rng.integers(0, 2, 200)
    crit = item * 2 + rng.normal(size=200)
    assert point_biserial(item, crit) == pytest.approx(stats.pointbiserialr(item, crit)[0])


def test_point_biserial_constant_is_nan():
    assert np.isnan(point_biserial(np.ones(10), np.arange(10)))


def test_score_responses_blank_is_wrong():
    df = pd.DataFrame({"Q1": ["A", "b", "", None], "Q2": ["C", "C", "D", " c "]})
    s = score_responses(df, {"Q1": "B", "Q2": "C"})
    assert s["Q1"].tolist() == [0, 1, 0, 0]
    assert s["Q2"].tolist() == [1, 1, 0, 1]


def test_score_responses_missing_item_raises():
    with pytest.raises(ValueError):
        score_responses(pd.DataFrame({"Q1": ["A"]}), {"Q9": "A"})


def test_group_masks_sizes():
    up, lo = group_masks(np.arange(100))
    assert up.sum() == 27 and lo.sum() == 27 and not (up & lo).any()
    assert lo[:27].all() and up[-27:].all()


def test_ctt_stats_small():
    stats_, summ = ctt_item_stats(pd.DataFrame(SMALL, columns=list("abcd")))
    assert stats_.p.tolist() == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert summ["kr20"] == pytest.approx(0.8)
    assert summ["sem"] == pytest.approx(np.sqrt(2.0) * np.sqrt(0.2))


def test_upper_lower_index_range(result):
    d = result.ctt.D_upper_lower
    assert ((d >= -1) & (d <= 1)).all()
    assert (result.ctt.p_upper - result.ctt.p_lower == d).all()


def test_reliability_reasonable(result):
    assert 0.7 < result.summary["kr20"] < 0.95


def test_weak_item_low_rpb(result, exam):
    c = result.ctt.set_index("item")
    for item in exam.planted["weak"]:
        assert c.loc[item, "r_pbis"] < 0.2


def test_corrected_rpb_below_uncorrected(result):
    ok = result.ctt[result.ctt.r_pbis > 0]
    assert (ok.r_pbis <= ok.r_pbis_uncorrected).all()
