"""Command line: python -m itemanalysis {demo,generate,analyze}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import charts, report
from .data import generate_exam, save_exam
from .pipeline import analyze


def run_analysis(responses, key, outdir, truth=None) -> dict:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    res = analyze(responses, key)
    chart_paths = charts.make_all(res, outdir, truth)
    report.write_html(res, outdir / "report.html", chart_paths)
    report.write_excel(res, outdir / "item_analysis.xlsx")
    res.flags.to_csv(outdir / "item_flags.csv", index=False)
    res.ctt.merge(res.irt_items, on="item").to_csv(outdir / "item_stats.csv", index=False)
    summary = dict(res.summary)
    if truth is not None:
        t = truth.merge(res.irt_items, on="item", suffixes=("_true", "_est"))
        t = t[~t.planted.fillna("").str.contains("miskey")]
        summary["recovery_r_b"] = float(np.corrcoef(t.b_true, t.b_est)[0, 1])
        summary["recovery_r_a"] = float(np.corrcoef(t.a_true, t.a_est)[0, 1])
        summary["rmse_b"] = float(np.sqrt(np.mean((t.b_true - t.b_est) ** 2)))
        summary["rmse_a"] = float(np.sqrt(np.mean((t.a_true - t.a_est) ** 2)))
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"result": res, "summary": summary, "charts": chart_paths}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="itemanalysis", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate synthetic exam, analyze, write report")
    d.add_argument("--out", default="outputs")
    d.add_argument("--data", default="data")
    d.add_argument("--students", type=int, default=800)
    d.add_argument("--items", type=int, default=30)
    d.add_argument("--seed", type=int, default=7)
    g = sub.add_parser("generate", help="write synthetic CSVs only")
    g.add_argument("--data", default="data")
    g.add_argument("--students", type=int, default=800)
    g.add_argument("--items", type=int, default=30)
    g.add_argument("--seed", type=int, default=7)
    a = sub.add_parser("analyze", help="analyze your own CSVs")
    a.add_argument("--responses", required=True)
    a.add_argument("--key", required=True)
    a.add_argument("--out", default="outputs")
    args = ap.parse_args(argv)

    if args.cmd in ("demo", "generate"):
        exam = generate_exam(args.students, args.items, args.seed)
        paths = save_exam(exam, args.data)
        print("wrote", ", ".join(str(p) for p in paths.values()))
        if args.cmd == "generate":
            return 0
        out = run_analysis(exam.responses, exam.key, args.out, exam.truth)
        print("planted:", exam.planted)
    else:
        resp = pd.read_csv(args.responses, dtype=str, keep_default_na=False)
        key = pd.read_csv(args.key, dtype=str)
        out = run_analysis(resp, key, args.out)
    s = out["summary"]
    keys = ["n_students", "n_items", "kr20", "cronbach_alpha", "sem", "mean_p",
            "irt_converged", "irt_iterations", "n_flag_critical", "n_flag_revise",
            "n_flag_review", "n_ok", "miskeys", "recovery_r_b", "recovery_r_a", "rmse_b", "rmse_a"]
    for k in keys:
        if k in s:
            v = s[k]
            print(f"{k:>16}: {v:.3f}" if isinstance(v, float) else f"{k:>16}: {v}")
    print("report:", Path(args.out) / "report.html")
    return 0
