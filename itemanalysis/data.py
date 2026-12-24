"""Synthetic exam data with known true parameters (for demos and tests).

The fictional client is "Brightfield Academy Network (fictional)". Every
response is generated here; nothing is downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPTIONS = ("A", "B", "C", "D")


@dataclass
class SyntheticExam:
    responses: pd.DataFrame          # student_id + one column per item (letters, "" = omitted)
    key: pd.DataFrame                # item, key   (the key AS SUPPLIED, including the miskey)
    truth: pd.DataFrame              # item, a, b, true_key, supplied_key, planted
    theta: np.ndarray                # true abilities
    planted: dict = field(default_factory=dict)


def item_names(n_items: int) -> list[str]:
    return [f"Q{j + 1:02d}" for j in range(n_items)]


def generate_exam(
    n_students: int = 800,
    n_items: int = 30,
    seed: int = 7,
    miskey_items: tuple[int, ...] = (11,),
    weak_items: tuple[int, ...] = (23,),
    nfd_items: tuple[int, ...] = (5, 17),
    omit_rate: float = 0.01,
) -> SyntheticExam:
    """Generate multiple-choice responses from a 2PL model.

    Indices in ``miskey_items`` etc. are 0-based item positions.

    * miskey_items: the supplied key points at a distractor, not the truly
      correct option (a classic data-entry mistake).
    * weak_items: near-zero discrimination (a = 0.15) - a badly written item.
    * nfd_items: one distractor that almost nobody chooses (non-functioning).
    """
    miskey_items = tuple(j for j in miskey_items if j < n_items)
    weak_items = tuple(j for j in weak_items if j < n_items)
    nfd_items = tuple(j for j in nfd_items if j < n_items)
    rng = np.random.default_rng(seed)
    names = item_names(n_items)
    theta = rng.normal(0.0, 1.0, n_students)
    a = np.clip(rng.lognormal(0.1, 0.3, n_items), 0.5, 2.5)
    b = np.clip(rng.normal(0.0, 0.9, n_items), -2.2, 2.2)
    for j in weak_items:
        a[j] = 0.15

    true_key = rng.choice(OPTIONS, size=n_items)
    supplied_key = true_key.copy()
    for j in miskey_items:
        others = [o for o in OPTIONS if o != true_key[j]]
        supplied_key[j] = others[0]

    p = 1.0 / (1.0 + np.exp(-a[None, :] * (theta[:, None] - b[None, :])))
    correct = rng.random((n_students, n_items)) < p

    # Distractor attractiveness: each distractor has a base weight and an
    # ability slope (low-ability students prefer the "best" distractor).
    resp = np.empty((n_students, n_items), dtype=object)
    for j in range(n_items):
        distractors = [o for o in OPTIONS if o != true_key[j]]
        base = rng.uniform(0.6, 1.4, 3)
        slope = rng.uniform(-0.6, 0.2, 3)
        if j in nfd_items:
            base[2] = 0.02
            slope[2] = 0.0
        logits = np.log(base)[None, :] + slope[None, :] * theta[:, None]
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        u = rng.random(n_students)[:, None]
        pick = (u > np.cumsum(w, axis=1)).sum(axis=1)
        pick = np.minimum(pick, 2)
        wrong_choice = np.array(distractors, dtype=object)[pick]
        resp[:, j] = np.where(correct[:, j], true_key[j], wrong_choice)

    omit = rng.random((n_students, n_items)) < omit_rate
    resp[omit] = ""

    responses = pd.DataFrame(resp, columns=names)
    responses.insert(0, "student_id", [f"S{i + 1:04d}" for i in range(n_students)])
    key = pd.DataFrame({"item": names, "key": supplied_key})
    planted_col = []
    for j in range(n_items):
        tags = []
        if j in miskey_items:
            tags.append("miskey")
        if j in weak_items:
            tags.append("weak")
        if j in nfd_items:
            tags.append("nfd")
        planted_col.append(";".join(tags))
    truth = pd.DataFrame({
        "item": names, "a": a, "b": b, "true_key": true_key,
        "supplied_key": supplied_key, "planted": planted_col,
    })
    planted = {
        "miskey": [names[j] for j in miskey_items],
        "weak": [names[j] for j in weak_items],
        "nfd": [names[j] for j in nfd_items],
    }
    return SyntheticExam(responses, key, truth, theta, planted)


def save_exam(exam: SyntheticExam, folder) -> dict:
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "responses": folder / "responses.csv",
        "key": folder / "answer_key.csv",
        "truth": folder / "true_parameters.csv",
    }
    exam.responses.to_csv(paths["responses"], index=False)
    exam.key.to_csv(paths["key"], index=False)
    exam.truth.to_csv(paths["truth"], index=False)
    return paths
