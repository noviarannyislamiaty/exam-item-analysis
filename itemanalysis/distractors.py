"""Distractor analysis and miskey detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ctt import group_masks, point_biserial


def _clean(col: pd.Series) -> pd.Series:
    return col.fillna("").astype(str).str.strip().str.upper()


def distractor_table(
    responses: pd.DataFrame,
    key: dict[str, str],
    total: np.ndarray,
    options: tuple[str, ...] = ("A", "B", "C", "D"),
    fraction: float = 0.27,
) -> pd.DataFrame:
    """One row per (item, option): choice proportions overall / upper / lower
    group and the option-rest point-biserial (1 = chose this option)."""
    upper, lower = group_masks(np.asarray(total), fraction)
    rows = []
    for item, k in key.items():
        col = _clean(responses[item]).to_numpy()
        keyed = (col == k).astype(float)
        rest = np.asarray(total, float) - keyed
        for opt in list(options) + ["OMIT"]:
            chose = (col == ("" if opt == "OMIT" else opt)).astype(float)
            rows.append({
                "item": item,
                "option": opt,
                "is_key": opt == k,
                "prop": chose.mean(),
                "prop_upper": chose[upper].mean(),
                "prop_lower": chose[lower].mean(),
                "r_option_rest": point_biserial(chose, rest) if opt != "OMIT" else np.nan,
            })
    return pd.DataFrame(rows)


def nonfunctioning_distractors(dt: pd.DataFrame, threshold: float = 0.05) -> pd.DataFrame:
    """Distractors chosen by fewer than ``threshold`` of all students."""
    d = dt[(~dt["is_key"]) & (dt["option"] != "OMIT")]
    return d[d["prop"] < threshold][["item", "option", "prop"]].reset_index(drop=True)


def detect_miskeys(dt: pd.DataFrame, min_gap: float = 0.10) -> pd.DataFrame:
    """Flag items where a distractor behaves like the right answer.

    Rule (all must hold):
      * the keyed option's option-rest correlation is <= 0.05, and
      * some distractor has a positive option-rest correlation that beats the
        key by at least ``min_gap``, and
      * the upper group picks that distractor more often than the key.
    The suggested key is that distractor.
    """
    out = []
    for item, g in dt[dt["option"] != "OMIT"].groupby("item", sort=False):
        keyrow = g[g["is_key"]]
        if keyrow.empty:
            continue
        keyrow = keyrow.iloc[0]
        dis = g[~g["is_key"]].sort_values("r_option_rest", ascending=False)
        if dis.empty:
            continue
        best = dis.iloc[0]
        r_key = keyrow["r_option_rest"]
        r_best = best["r_option_rest"]
        if (
            np.isfinite(r_best)
            and (not np.isfinite(r_key) or r_key <= 0.05)
            and r_best > 0
            and r_best - (r_key if np.isfinite(r_key) else 0) >= min_gap
            and best["prop_upper"] > keyrow["prop_upper"]
        ):
            out.append({
                "item": item,
                "supplied_key": keyrow["option"],
                "suggested_key": best["option"],
                "r_key": r_key,
                "r_suggested": r_best,
                "upper_prop_key": keyrow["prop_upper"],
                "upper_prop_suggested": best["prop_upper"],
            })
    return pd.DataFrame(out, columns=[
        "item", "supplied_key", "suggested_key", "r_key", "r_suggested",
        "upper_prop_key", "upper_prop_suggested",
    ])
