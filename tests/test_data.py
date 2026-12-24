import numpy as np

from itemanalysis.data import OPTIONS, generate_exam, item_names, save_exam


def test_shapes(exam):
    assert exam.responses.shape == (800, 31)
    assert len(exam.key) == 30 and len(exam.truth) == 30


def test_deterministic_seed():
    a = generate_exam(100, 10, seed=3)
    b = generate_exam(100, 10, seed=3)
    assert a.responses.equals(b.responses)


def test_different_seed_differs():
    a = generate_exam(100, 10, seed=3)
    b = generate_exam(100, 10, seed=4)
    assert not a.responses.equals(b.responses)


def test_values_are_valid_letters(exam):
    vals = set(np.unique(exam.responses.iloc[:, 1:].to_numpy().astype(str)))
    assert vals <= set(OPTIONS) | {""}


def test_planted_miskey_differs_from_truth(exam):
    t = exam.truth.set_index("item")
    for item in exam.planted["miskey"]:
        assert t.loc[item, "true_key"] != t.loc[item, "supplied_key"]
    others = t.drop(index=exam.planted["miskey"])
    assert (others.true_key == others.supplied_key).all()


def test_item_names():
    assert item_names(3) == ["Q01", "Q02", "Q03"]


def test_save_exam_roundtrip(tmp_path, exam):
    import pandas as pd

    paths = save_exam(exam, tmp_path)
    df = pd.read_csv(paths["responses"], dtype=str, keep_default_na=False)
    assert df.shape == exam.responses.shape
    assert pd.read_csv(paths["truth"]).planted.notna().any()
