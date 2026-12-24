"""Static PNG charts (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .irt import prob_2pl  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STATUS = {"critical": "#dc3c3d", "revise": "#f18a59", "review": "#fbb315", "ok": "#257de0"}
MARKERS = {"critical": "X", "revise": "D", "review": "s", "ok": "o"}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")


def item_map(res, path):
    df = res.ctt.merge(res.flags[["item", "severity"]], on="item")
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
    ax.axhspan(-1, 0.2, color="#fdecec", zorder=0)
    ax.axhline(0.2, color=INK2, linestyle="--", linewidth=1)
    for x in (0.2, 0.9):
        ax.axvline(x, color=INK2, linestyle=":", linewidth=1)
    for sev in ("ok", "review", "revise", "critical"):
        d = df[df.severity == sev]
        if len(d):
            ax.scatter(d.p, d.r_pbis, s=60, c=STATUS[sev], marker=MARKERS[sev],
                       edgecolors="white", linewidths=1.5, label=f"{sev} ({len(d)})", zorder=3)
    for r in df[df.severity != "ok"].itertuples():
        ax.annotate(r.item, (r.p, r.r_pbis), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(min(-0.2, df.r_pbis.min() - 0.05), max(0.8, df.r_pbis.max() + 0.05))
    _style(ax, "Item map: difficulty vs discrimination",
           "Difficulty p (proportion correct)", "Corrected point-biserial r")
    ax.text(0.01, 0.17, "r < 0.20: weak item zone", fontsize=8, color=INK2, va="top")
    ax.legend(frameon=False, loc="upper left", title="Flag", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def icc_chart(res, path, items=None):
    if items is None:
        flagged = res.flags[res.flags.severity.isin(["critical", "revise"])].item.tolist()[:3]
        ok = res.flags[res.flags.severity == "ok"].item.tolist()[:1]
        items = flagged + ok
    items = items[:4]
    grid = np.linspace(-4, 4, 200)
    irt = res.irt_items.set_index("item")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    for i, it in enumerate(items):
        a, b = irt.loc[it, "a"], irt.loc[it, "b"]
        ax.plot(grid, prob_2pl(grid, [a], [b])[:, 0], color=SERIES[i], linewidth=2,
                label=f"{it} (a={a:.2f}, b={b:.2f})")
    _style(ax, "Item characteristic curves (2PL)", "Ability θ", "P(correct)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def information_chart(res, path):
    ic = res.info_curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130)
    ax1.plot(ic.theta, ic.information, color=SERIES[0], linewidth=2)
    ax1.fill_between(ic.theta, ic.information, color=SERIES[0], alpha=0.12)
    _style(ax1, "Test information", "Ability θ", "Information I(θ)")
    ax2.plot(ic.theta, ic.se_theta, color=SERIES[0], linewidth=2)
    ax2.set_ylim(0, min(2.0, ic.se_theta.max() * 1.05))
    _style(ax2, "Conditional standard error", "Ability θ", "SE(θ) = 1/√I(θ)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def wright_map(res, path):
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=130)
    ax.hist(res.abilities.theta_eap, bins=30, color="#84b9f3", edgecolor="white", linewidth=2,
            label="Students (EAP θ)")
    ymax = ax.get_ylim()[1]
    bs = np.clip(res.irt_items.b, -4, 4)
    ax.scatter(bs, np.full(len(bs), -ymax * 0.06), marker="|", s=200, color=INK, label="Item difficulty b")
    ax.set_ylim(-ymax * 0.12, ymax)
    ax.set_xlim(-4, 4)
    _style(ax, "Wright map: student ability vs item difficulty", "Logit scale", "Students")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def distractor_chart(res, item, path):
    d = res.distractors[(res.distractors.item == item) & (res.distractors.option != "OMIT")]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.bar(x - 0.21, d.prop_lower, width=0.4, color=SERIES[1], label="Lower 27%")
    ax.bar(x + 0.21, d.prop_upper, width=0.4, color=SERIES[0], label="Upper 27%")
    labels = [f"{o}{' (key)' if k else ''}" for o, k in zip(d.option, d.is_key)]
    ax.set_xticks(x, labels)
    _style(ax, f"Distractor analysis: {item}", "Option", "Share choosing option")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def recovery_chart(res, truth, path):
    t = truth.merge(res.irt_items, on="item", suffixes=("_true", "_est"))
    t = t[~t.planted.fillna("").str.contains("miskey")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=130)
    for ax, col, name in ((ax1, "b", "difficulty b"), (ax2, "a", "discrimination a")):
        ax.scatter(t[f"{col}_true"], t[f"{col}_est"], s=50, color=SERIES[0], edgecolors="white", linewidths=1.5)
        lo = min(t[f"{col}_true"].min(), t[f"{col}_est"].min())
        hi = max(t[f"{col}_true"].max(), t[f"{col}_est"].max())
        ax.plot([lo, hi], [lo, hi], color=INK2, linestyle="--", linewidth=1)
        r = np.corrcoef(t[f"{col}_true"], t[f"{col}_est"])[0, 1]
        _style(ax, f"Recovery of {name} (r = {r:.3f})", "True (simulated)", "Estimated")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all(res, outdir, truth=None) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {
        "item_map": outdir / "item_map.png",
        "icc": outdir / "icc_curves.png",
        "information": outdir / "test_information.png",
        "wright_map": outdir / "wright_map.png",
    }
    item_map(res, paths["item_map"])
    icc_chart(res, paths["icc"])
    information_chart(res, paths["information"])
    wright_map(res, paths["wright_map"])
    focus = res.miskeys.item.tolist()[:1] or res.flags.item.tolist()[:1]
    if focus:
        paths["distractor"] = outdir / f"distractors_{focus[0]}.png"
        distractor_chart(res, focus[0], paths["distractor"])
    if truth is not None:
        paths["recovery"] = outdir / "parameter_recovery.png"
        recovery_chart(res, truth, paths["recovery"])
    return paths
