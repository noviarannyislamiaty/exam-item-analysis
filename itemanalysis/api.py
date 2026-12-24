"""Optional FastAPI service. Run: uvicorn itemanalysis.api:app"""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .pipeline import analyze

app = FastAPI(title="Exam Item Analysis API", version="1.0.0")


class AnalyzeRequest(BaseModel):
    responses: list[dict[str, str]]   # each: {"student_id": "...", "Q01": "A", ...}
    key: dict[str, str]               # {"Q01": "A", ...}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze_endpoint(req: AnalyzeRequest):
    try:
        df = pd.DataFrame(req.responses).fillna("")
        res = analyze(df, req.key)
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    s = {k: v for k, v in res.summary.items()}
    return {
        "summary": s,
        "items": res.ctt.merge(res.irt_items, on="item").round(4).to_dict(orient="records"),
        "flags": res.flags.to_dict(orient="records"),
        "miskeys": res.miskeys.round(4).to_dict(orient="records"),
    }
