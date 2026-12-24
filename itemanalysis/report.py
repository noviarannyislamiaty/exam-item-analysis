"""HTML and Excel reports."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

CLIENT = "Brightfield Academy Network (fictional)"


def _table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in df.itertuples(index=False)
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_html(res, path, charts: dict | None = None, title="Exam item analysis") -> Path:
    path = Path(path)
    s = res.summary
    charts = charts or {}
    imgs = "".join(
        f'<figure><img src="{html.escape(Path(p).name)}" alt="{html.escape(k)} chart"></figure>'
        for k, p in charts.items()
    )
    tiles = [
        ("Students", s["n_students"]), ("Items", s["n_items"]),
        ("KR-20", f"{s['kr20']:.3f}"), ("SEM (raw)", f"{s['sem']:.2f}"),
        ("Mean score", f"{s['mean_score']:.1f}"),
        ("Items to fix now", s["n_flag_critical"]),
        ("Items to revise", s["n_flag_revise"]),
    ]
    tile_html = "".join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>' for k, v in tiles)
    flagged = res.flags[res.flags.severity != "ok"][["item", "severity", "codes", "teacher_feedback"]]
    item_tbl = res.ctt.merge(res.irt_items, on="item")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>
body{{font-family:system-ui,sans-serif;color:#191919;max-width:1100px;margin:24px auto;padding:0 16px}}
h1{{margin-bottom:0}} .sub{{color:#666}}
.tiles{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}}
.tile{{border:1px solid #e6e6e6;border-radius:8px;padding:10px 14px;min-width:110px}}
.tile b{{display:block;font-size:22px}} .tile span{{color:#666;font-size:13px}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0 24px}}
th,td{{border-bottom:1px solid #e6e6e6;padding:4px 8px;text-align:left;vertical-align:top}}
figure{{margin:12px 0}} img{{max-width:100%}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="sub">Client: {html.escape(CLIENT)} &middot; synthetic data &middot; CTT + 2PL IRT (MML-EM)</p>
<div class="tiles">{tile_html}</div>
<h2>Items needing attention</h2>{_table(flagged)}
<h2>Charts</h2>{imgs}
<h2>Item statistics (CTT + IRT)</h2>{_table(item_tbl)}
<h2>Suspected miskeys</h2>{_table(res.miskeys) if len(res.miskeys) else "<p>None detected.</p>"}
<h2>Non-functioning distractors</h2>{_table(res.nfd) if len(res.nfd) else "<p>None.</p>"}
<h2>Summary (JSON)</h2><pre>{html.escape(json.dumps(s, indent=2, default=str))}</pre>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path


def write_excel(res, path) -> Path:
    path = Path(path)
    summary = pd.DataFrame([(k, str(v) if isinstance(v, list) else v) for k, v in res.summary.items()],
                           columns=["metric", "value"])
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        res.flags.to_excel(xw, sheet_name="Flags", index=False)
        res.ctt.merge(res.irt_items, on="item").to_excel(xw, sheet_name="Items", index=False)
        res.distractors.to_excel(xw, sheet_name="Distractors", index=False)
        res.miskeys.to_excel(xw, sheet_name="Miskeys", index=False)
        res.abilities.to_excel(xw, sheet_name="Students", index=False)
        res.info_curve.to_excel(xw, sheet_name="TestInformation", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(60, max(9, width + 2))
            ws.freeze_panes = "A2"
    return path
