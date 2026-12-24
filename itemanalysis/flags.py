"""Rule-based item flags with plain-English reasons."""
from __future__ import annotations

import pandas as pd

DEFAULT_RULES = {
    "p_hard": 0.20,          # fewer than 20% correct
    "p_easy": 0.90,          # more than 90% correct
    "r_low": 0.20,           # corrected point-biserial below 0.20
    "alpha_gain": 0.005,     # deleting the item raises alpha by more than this
    "a_low": 0.50,           # IRT discrimination below 0.50
}

SEVERITY_ORDER = {"critical": 0, "revise": 1, "review": 2, "ok": 3}


def flag_items(
    ctt: pd.DataFrame,
    alpha: float,
    irt: pd.DataFrame | None = None,
    miskeys: pd.DataFrame | None = None,
    nfd: pd.DataFrame | None = None,
    rules: dict | None = None,
) -> pd.DataFrame:
    r = {**DEFAULT_RULES, **(rules or {})}
    irt_map = irt.set_index("item") if irt is not None else None
    mk = {row.item: row for row in miskeys.itertuples()} if miskeys is not None and len(miskeys) else {}
    nfd_map: dict[str, list[str]] = {}
    if nfd is not None:
        for row in nfd.itertuples():
            nfd_map.setdefault(row.item, []).append(f"{row.option} ({row.prop:.1%})")

    rows = []
    for s in ctt.itertuples():
        reasons, codes, sev = [], [], "ok"

        def bump(level):
            nonlocal sev
            if SEVERITY_ORDER[level] < SEVERITY_ORDER[sev]:
                sev = level

        if s.item in mk:
            m = mk[s.item]
            codes.append("MISKEY")
            reasons.append(
                f"Possible wrong answer key: the key says {m.supplied_key}, but strong students "
                f"chose {m.suggested_key} more often ({m.upper_prop_suggested:.0%} vs "
                f"{m.upper_prop_key:.0%}). Check the key before releasing scores."
            )
            bump("critical")
        if s.r_pbis < 0:
            codes.append("NEG_DISC")
            reasons.append(
                f"Negative discrimination (r = {s.r_pbis:.2f}): students who did worse overall "
                "got this item right more often than strong students."
            )
            bump("critical")
        elif s.r_pbis < r["r_low"]:
            codes.append("LOW_DISC")
            reasons.append(
                f"Low discrimination (r = {s.r_pbis:.2f} < {r['r_low']:.2f}): the item barely "
                "separates stronger from weaker students; wording may be ambiguous."
            )
            bump("revise")
        if s.p < r["p_hard"]:
            codes.append("TOO_HARD")
            reasons.append(f"Very hard: only {s.p:.1%} answered correctly.")
            bump("review")
        if s.p > r["p_easy"]:
            codes.append("TOO_EASY")
            reasons.append(f"Very easy: {s.p:.1%} answered correctly, so it adds little information.")
            bump("review")
        if s.alpha_if_deleted - alpha > r["alpha_gain"]:
            codes.append("ALPHA_UP")
            reasons.append(
                f"Removing this item would raise reliability from {alpha:.3f} to {s.alpha_if_deleted:.3f}."
            )
            bump("revise")
        if irt_map is not None and s.item in irt_map.index:
            a = irt_map.loc[s.item, "a"]
            if a < r["a_low"]:
                codes.append("IRT_LOW_A")
                reasons.append(f"IRT slope a = {a:.2f} is below {r['a_low']:.2f} (flat curve).")
                bump("revise")
        if s.item in nfd_map:
            codes.append("NFD")
            reasons.append(
                "Non-functioning distractor(s): " + ", ".join(nfd_map[s.item])
                + " chosen by under 5% of students; replace with a plausible wrong answer."
            )
            bump("review")
        rows.append({
            "item": s.item,
            "severity": sev,
            "codes": ";".join(codes),
            "reasons": " ".join(reasons) if reasons else "No issues found.",
        })
    out = pd.DataFrame(rows)
    out["_o"] = out["severity"].map(SEVERITY_ORDER)
    return out.sort_values(["_o", "item"]).drop(columns="_o").reset_index(drop=True)
