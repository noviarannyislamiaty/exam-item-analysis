import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from itemanalysis.api import app
from itemanalysis.cli import main
from itemanalysis.pipeline import analyze, key_to_dict


@pytest.fixture(scope="module")
def demo_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    rc = main(["demo", "--out", str(d / "out"), "--data", str(d / "data"),
               "--students", "500", "--items", "25"])
    assert rc == 0
    return d


def test_demo_writes_pngs(demo_dir):
    pngs = list((demo_dir / "out").glob("*.png"))
    assert len(pngs) >= 5
    for p in pngs:
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_demo_summary_json(demo_dir):
    s = json.loads((demo_dir / "out" / "summary.json").read_text())
    assert s["recovery_r_b"] > 0.9 and "kr20" in s


def test_html_report_content(demo_dir):
    html = (demo_dir / "out" / "report.html").read_text()
    assert "Brightfield Academy Network (fictional)" in html
    assert "item_map.png" in html and "KR-20" in html


def test_excel_sheets(demo_dir):
    wb = load_workbook(demo_dir / "out" / "item_analysis.xlsx", read_only=True)
    assert {"Summary", "Flags", "Items", "Distractors", "Miskeys", "Students"} <= set(wb.sheetnames)


def test_cli_analyze_own_csv(demo_dir, tmp_path):
    rc = main(["analyze", "--responses", str(demo_dir / "data" / "responses.csv"),
               "--key", str(demo_dir / "data" / "answer_key.csv"), "--out", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "item_flags.csv").exists()
    assert "recovery_r_b" not in json.loads((tmp_path / "summary.json").read_text())


def test_key_to_dict_validation():
    with pytest.raises(ValueError):
        key_to_dict(pd.DataFrame({"q": ["Q1"], "ans": ["A"]}))
    assert key_to_dict({"Q1": " b"}) == {"Q1": "B"}


def test_analyze_needs_students():
    with pytest.raises(ValueError):
        analyze(pd.DataFrame({"Q1": ["A"], "Q2": ["B"]}), {"Q1": "A", "Q2": "B"})


def test_api_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_api_analyze(exam):
    body = {
        "responses": exam.responses.head(300).to_dict(orient="records"),
        "key": dict(zip(exam.key.item, exam.key.key)),
    }
    r = TestClient(app).post("/analyze", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["summary"]["n_items"] == 30 and len(j["items"]) == 30
    assert "Q12" in [m["item"] for m in j["miskeys"]]


def test_api_bad_key_422(exam):
    body = {"responses": exam.responses.head(20).to_dict(orient="records"), "key": {"NOPE": "A"}}
    assert TestClient(app).post("/analyze", json=body).status_code == 422
