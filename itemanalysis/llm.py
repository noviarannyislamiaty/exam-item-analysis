"""Teacher-facing feedback for flagged items.

Default: a deterministic, offline template (no network, same output every run).
Optional: any LLM can be plugged in through ``CallableAdapter`` (pass your own
function) or ``HTTPChatAdapter`` (an OpenAI-style /chat/completions endpoint
read from env vars). The HTTP path was NOT exercised in this project's tests
or demo because no API key was available; tests only check that it refuses to
run without configuration.
"""
from __future__ import annotations

import os
from typing import Callable, Protocol

ADVICE = {
    "MISKEY": "Verify the answer key first; if the key is wrong, rescore everyone.",
    "NEG_DISC": "Read the stem and options with a colleague; look for a trick or a second defensible answer.",
    "LOW_DISC": "Tighten the wording and make sure only one option is clearly best.",
    "TOO_HARD": "Check that the topic was taught and that the stem is not misleading.",
    "TOO_EASY": "Keep it as a warm-up item or make the distractors more plausible.",
    "ALPHA_UP": "Consider dropping or rewriting it before the next sitting.",
    "IRT_LOW_A": "The item measures little of the shared skill; rewrite or replace.",
    "NFD": "Replace the unused option with a common student misconception.",
}


class FeedbackAdapter(Protocol):
    def rewrite(self, item: str, codes: list[str], reasons: str) -> str: ...


class OfflineTemplateAdapter:
    name = "offline-template"

    def rewrite(self, item: str, codes: list[str], reasons: str) -> str:
        if not codes:
            return f"{item}: works as intended. No action needed."
        steps = " ".join(f"({i + 1}) {ADVICE[c]}" for i, c in enumerate(codes) if c in ADVICE)
        return f"{item}: {reasons} Suggested next steps: {steps}"


class CallableAdapter:
    """Wrap any function prompt -> text (e.g. a client SDK call)."""

    name = "callable"

    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def rewrite(self, item: str, codes: list[str], reasons: str) -> str:
        prompt = (
            "Rewrite this exam item diagnosis as two short, friendly sentences for a "
            f"school teacher. Keep every number. Item {item}. Codes: {', '.join(codes)}. "
            f"Diagnosis: {reasons}"
        )
        return self.fn(prompt).strip()


class HTTPChatAdapter(CallableAdapter):
    """OpenAI-compatible chat endpoint configured by LLM_API_URL, LLM_API_KEY, LLM_MODEL."""

    name = "http-chat"

    def __init__(self, url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.url = url or os.environ.get("LLM_API_URL")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL", "default")
        if not self.url or not self.api_key:
            raise RuntimeError("HTTPChatAdapter needs LLM_API_URL and LLM_API_KEY")
        super().__init__(self._call)

    def _call(self, prompt: str) -> str:  # pragma: no cover - needs a real endpoint
        import httpx

        r = httpx.post(
            self.url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}]},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


def add_feedback(flags, adapter: FeedbackAdapter | None = None):
    adapter = adapter or OfflineTemplateAdapter()
    flags = flags.copy()
    flags["teacher_feedback"] = [
        adapter.rewrite(r.item, [c for c in r.codes.split(";") if c], r.reasons)
        for r in flags.itertuples()
    ]
    return flags
