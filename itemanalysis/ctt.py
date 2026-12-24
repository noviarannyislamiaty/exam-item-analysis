"""Classical Test Theory statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def score_responses(responses: pd.DataFrame, key: dict[str, str]) -> pd.DataFrame:
    """Score letter responses 0/1 against a key. Omitted/blank = 0."""
    missing = [i for i in key if i not in responses.columns]
    if missing:
        raise ValueError(f"items in key not found in responses: {missing}")
    out = {}
    for item, k in key.items():
        col = responses[item].fillna("").astype(str).str.strip().str.upper()
        out[item] = (col == str(k).strip().upper()).astype(int)
    return pd.DataFrame(out, index=responses.index)


def kr20(scores: np.ndarray) -> float:
    """Kuder-Richardson 20 for dichotomous items (population variances)."""
    x = np.asarray(scores, dtype=float)
    k = x.shape[1]
    if k < 2:
        raise ValueError("KR-20 needs at least 2 items")
    p = x.mean(axis=0)
    total_var = x.sum(axis=1).var()
    if total_var == 0:
        return float("nan")
    return float(k / (k - 1) * (1 - np.sum(p * (1 - p)) / total_var))


def cronbach_alpha(scores: np.ndarray) -> float:
    x = np.asarray(scores, dtype=float)
    k = x.shape[1]
    if k < 2:
        raise ValueError("alpha needs at least 2 items")
    total_var = x.sum(axis=1).var()
    if total_var == 0:
        return float("nan")
    return float(k / (k - 1) * (1 - x.var(axis=0).sum() / total_var))


def alpha_if_deleted(scores: np.ndarray) -> np.ndarray:
    x = np.asarray(scores, dtype=float)
    return np.array([cronbach_alpha(np.delete(x, j, axis=1)) for j in range(x.shape[1])])


def point_biserial(item: np.ndarray, criterion: np.ndarray) -> float:
    item = np.asarray(item, dtype=float)
    criterion = np.asarray(criterion, dtype=float)
    if item.std() == 0 or criterion.std() == 0:
        return float("nan")
    return float(np.corrcoef(item, criterion)[0, 1])


def group_masks(total: np.ndarray, fraction: float = 0.27) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower groups by total score (Kelley's 27%). Ties broken by order."""
    n = len(total)
    g = max(1, int(round(n * fraction)))
    order = np.argsort(total, kind="stable")
    lower = np.zeros(n, bool)
    upper = np.zeros(n, bool)
    lower[order[:g]] = True
    upper[order[-g:]] = True
    return upper, lower


def ctt_item_stats(scored: pd.DataFrame, fraction: float = 0.27) -> tuple[pd.DataFrame, dict]:
    x = scored.to_numpy(dtype=float)
    total = x.sum(axis=1)
    upper, lower = group_masks(total, fraction)
    rows = []
    aid = alpha_if_deleted(x)
    for j, item in enumerate(scored.columns):
        rest = total - x[:, j]
        rows.append({
            "item": item,
            "p": x[:, j].mean(),
            "r_pbis": point_biserial(x[:, j], rest),          # corrected (item-rest)
            "r_pbis_uncorrected": point_biserial(x[:, j], total),
            "p_upper": x[upper, j].mean(),
            "p_lower": x[lower, j].mean(),
            "D_upper_lower": x[upper, j].mean() - x[lower, j].mean(),
            "alpha_if_deleted": aid[j],
        })
    stats = pd.DataFrame(rows)
    alpha = cronbach_alpha(x)
    sd = total.std()
    summary = {
        "n_students": int(x.shape[0]),
        "n_items": int(x.shape[1]),
        "mean_score": float(total.mean()),
        "sd_score": float(sd),
        "kr20": kr20(x),
        "cronbach_alpha": alpha,
        "sem": float(sd * np.sqrt(max(0.0, 1 - alpha))),
        "mean_p": float(stats["p"].mean()),
        "mean_r_pbis": float(stats["r_pbis"].mean()),
    }
    return stats, summary
