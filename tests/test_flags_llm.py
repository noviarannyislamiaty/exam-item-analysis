import pandas as pd
import pytest

from itemanalysis.flags import flag_items
from itemanalysis.llm import CallableAdapter, HTTPChatAdapter, OfflineTemplateAdapter, add_feedback


def test_miskey_is_critical(result, exam):
    f = result.flags.set_index("item")
    for item in exam.planted["miskey"]:
        assert f.loc[item, "severity"] == "critical"
        assert "MISKEY" in f.loc[item, "codes"]


def test_weak_item_revise(result, exam):
    f = result.flags.set_index("item")
    for item in exam.planted["weak"]:
        assert f.loc[item, "severity"] in ("revise", "critical")
        assert "LOW_DISC" in f.loc[item, "codes"]


def test_flags_sorted_by_severity(result):
    order = {"critical": 0, "revise": 1, "review": 2, "ok": 3}
    s = result.flags.severity.map(order).tolist()
    assert s == sorted(s)


def test_every_flag_has_reason(result):
    assert (result.flags.reasons.str.len() > 5).all()


def test_too_easy_and_too_hard_rules():
    ctt = pd.DataFrame({
        "item": ["E", "H"], "p": [0.95, 0.1], "r_pbis": [0.3, 0.3], "alpha_if_deleted": [0.7, 0.7],
    })
    f = flag_items(ctt, 0.7).set_index("item")
    assert "TOO_EASY" in f.loc["E", "codes"] and "TOO_HARD" in f.loc["H", "codes"]


def test_custom_rule_threshold():
    ctt = pd.DataFrame({"item": ["X"], "p": [0.5], "r_pbis": [0.25], "alpha_if_deleted": [0.7]})
    assert flag_items(ctt, 0.7).severity[0] == "ok"
    assert flag_items(ctt, 0.7, rules={"r_low": 0.3}).severity[0] == "revise"


def test_offline_feedback_deterministic(result):
    a = add_feedback(result.flags.drop(columns="teacher_feedback"))
    b = add_feedback(result.flags.drop(columns="teacher_feedback"))
    assert a.teacher_feedback.equals(b.teacher_feedback)


def test_offline_feedback_ok_item():
    assert "No action needed" in OfflineTemplateAdapter().rewrite("Q1", [], "")


def test_callable_adapter_used(result):
    seen = []
    adapter = CallableAdapter(lambda prompt: (seen.append(prompt), "rewritten")[1])
    out = add_feedback(result.flags.head(2).drop(columns="teacher_feedback"), adapter)
    assert (out.teacher_feedback == "rewritten").all() and len(seen) == 2
    assert "Keep every number" in seen[0]


def test_http_adapter_requires_config(monkeypatch):
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        HTTPChatAdapter()
