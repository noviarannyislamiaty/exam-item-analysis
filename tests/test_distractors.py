import numpy as np
import pandas as pd

from itemanalysis.distractors import detect_miskeys, distractor_table, nonfunctioning_distractors


def test_proportions_sum_to_one(result):
    s = result.distractors.groupby("item").prop.sum()
    assert np.allclose(s, 1.0)


def test_one_key_per_item(result):
    assert (result.distractors.groupby("item").is_key.sum() == 1).all()


def test_planted_miskey_detected(result, exam):
    assert set(exam.planted["miskey"]) <= set(result.miskeys.item)


def test_miskey_suggests_true_key(result, exam):
    t = exam.truth.set_index("item")
    for r in result.miskeys.itertuples():
        assert r.suggested_key == t.loc[r.item, "true_key"]


def test_no_false_miskeys(result, exam):
    assert set(result.miskeys.item) == set(exam.planted["miskey"])


def test_planted_nfd_detected(result, exam):
    assert set(exam.planted["nfd"]) <= set(result.nfd.item)


def test_nfd_never_lists_key(result):
    keys = result.distractors[result.distractors.is_key][["item", "option"]]
    merged = result.nfd.merge(keys, on=["item", "option"])
    assert merged.empty


def test_key_option_positive_correlation_on_good_items(result, exam):
    d = result.distractors
    good = d[d.is_key & ~d.item.isin(exam.planted["miskey"] + exam.planted["weak"])]
    assert (good.r_option_rest > 0.15).all()


def test_tiny_handmade_miskey():
    # strong students all pick B, key says A
    resp = pd.DataFrame({
        "Q1": ["B"] * 6 + ["A"] * 4,
        "Q2": ["C"] * 6 + ["D"] * 4,
        "Q3": ["A"] * 5 + ["B"] * 5,
    })
    key = {"Q1": "A", "Q2": "C", "Q3": "A"}
    total = (resp["Q2"] == "C").astype(int).to_numpy() + (resp["Q3"] == "A").astype(int).to_numpy() + (resp["Q1"] == "A").astype(int).to_numpy()
    dt = distractor_table(resp, key, total, ("A", "B", "C", "D"), fraction=0.3)
    mk = detect_miskeys(dt)
    assert mk.item.tolist() == ["Q1"]
    assert mk.suggested_key.iloc[0] == "B"


def test_nfd_threshold_param(result):
    strict = nonfunctioning_distractors(result.distractors, 0.0)
    assert strict.empty
