"""End-to-end analysis: responses + key -> all tables."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ctt import ctt_item_stats, score_responses
from .distractors import detect_miskeys, distractor_table, nonfunctioning_distractors
from .flags import flag_items
from .irt import IRTResult, fit_2pl, test_information
from .llm import add_feedback


@dataclass
class AnalysisResult:
    scored: pd.DataFrame
    ctt: pd.DataFrame
    summary: dict
    distractors: pd.DataFrame
    nfd: pd.DataFrame
    miskeys: pd.DataFrame
    irt_items: pd.DataFrame
    irt: IRTResult
    abilities: pd.DataFrame
    flags: pd.DataFrame
    info_curve: pd.DataFrame


def key_to_dict(key) -> dict[str, str]:
    if isinstance(key, dict):
        return {str(k): str(v).strip().upper() for k, v in key.items()}
    df = key
    if not {"item", "key"} <= set(df.columns):
        raise ValueError("key table must have columns 'item' and 'key'")
    return {str(r.item): str(r.key).strip().upper() for r in df.itertuples()}


def analyze(responses: pd.DataFrame, key, options=("A", "B", "C", "D"), adapter=None,
            nfd_threshold: float = 0.05) -> AnalysisResult:
    key = key_to_dict(key)
    if len(responses) < 2:
        raise ValueError("need at least 2 students")
    scored = score_responses(responses, key)
    ctt, summary = ctt_item_stats(scored)
    total = scored.sum(axis=1).to_numpy()
    dt = distractor_table(responses, key, total, options)
    nfd = nonfunctioning_distractors(dt, nfd_threshold)
    mk = detect_miskeys(dt)
    irt = fit_2pl(scored.to_numpy(float))
    irt_items = pd.DataFrame({"item": scored.columns, "a": irt.a, "b": irt.b})
    ids = responses["student_id"] if "student_id" in responses.columns else pd.Series(range(len(responses)))
    abilities = pd.DataFrame({
        "student_id": ids.to_numpy(), "raw_score": total,
        "theta_eap": irt.theta, "theta_se": irt.theta_se,
    })
    flags = add_feedback(flag_items(ctt, summary["cronbach_alpha"], irt_items, mk, nfd), adapter)
    grid = np.linspace(-4, 4, 161)
    info = test_information(grid, irt.a, irt.b)
    info_curve = pd.DataFrame({"theta": grid, "information": info, "se_theta": 1 / np.sqrt(info)})
    summary.update({
        "irt_converged": bool(irt.converged), "irt_iterations": int(irt.n_iter),
        "irt_loglik": irt.loglik,
        "theta_peak_information": float(grid[np.argmax(info)]),
        "max_information": float(info.max()),
        "n_flag_critical": int((flags.severity == "critical").sum()),
        "n_flag_revise": int((flags.severity == "revise").sum()),
        "n_flag_review": int((flags.severity == "review").sum()),
        "n_ok": int((flags.severity == "ok").sum()),
        "miskeys": mk["item"].tolist(),
    })
    return AnalysisResult(scored, ctt, summary, dt, nfd, mk, irt_items, irt, abilities, flags, info_curve)
