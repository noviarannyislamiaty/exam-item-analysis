# Exam Item Analysis: CTT, IRT & Distractor Report

A small, dependency-light Python toolkit that tells a school which multiple-choice
questions are working, which are broken, and why — in plain English — from nothing
more than a response sheet and an answer key.

> **Client (fictional):** Brightfield Academy Network (fictional), a group of
> schools that runs common end-of-term exams. All data in this repository is
> **synthetic**, generated in code with known true parameters. No real students,
> schools or brands are involved.

## The client problem

After every common exam the academic team had a spreadsheet of A/B/C/D answers
and one question: *"Which items should we fix before the next sitting?"*
They had no quick way to

- spot a **wrong answer key** before scores were released,
- see which questions **fail to separate** strong from weak students,
- find **distractors nobody picks** (wasted options),
- know how **reliable** the test was and where on the ability scale it measures well.

## The solution

`itemanalysis` reads the responses and the key and produces:

| Layer | What is computed |
|---|---|
| Classical Test Theory | difficulty *p*, corrected point-biserial (item–rest), upper–lower 27% index *D*, KR-20 / Cronbach's α, α-if-item-deleted, SEM |
| Distractor analysis | share choosing each option overall / upper 27% / lower 27%, option–rest correlation, **non-functioning distractors** (< 5%), **miskey detection** with a suggested correct key |
| 2PL IRT | item slope *a* and difficulty *b* by marginal maximum likelihood (Bock–Aitkin EM, 41-point quadrature, vectorised Fisher scoring, weak normal priors), EAP ability θ with posterior SD, test information and conditional SE curve |
| Flags | `critical` / `revise` / `review` / `ok`, each with a plain-English reason and suggested next steps for teachers |
| Outputs | HTML report, Excel workbook (7 sheets), CSVs, PNG charts (item map, ICCs, test information, Wright map, distractor chart, parameter recovery) |
| Interfaces | CLI (`python -m itemanalysis ...`) and an optional FastAPI service |

### Architecture

```mermaid
flowchart LR
    A[responses.csv<br/>answer_key.csv] --> B[score_responses]
    B --> C[CTT stats<br/>p, r_pbis, D, KR-20, SEM]
    A --> D[Distractor table<br/>NFD + miskey detection]
    B --> E[2PL IRT<br/>MML-EM, EAP theta]
    C --> F[Rule-based flags<br/>+ plain-English reasons]
    D --> F
    E --> F
    F --> G[Feedback adapter<br/>offline template / optional LLM]
    G --> H[HTML report · Excel · CSV · PNG charts]
    E --> H
```

```
itemanalysis/
  data.py         synthetic exam generator (known a, b, theta, planted problems)
  ctt.py          scoring, KR-20, alpha, alpha-if-deleted, point-biserial, groups
  distractors.py  option table, non-functioning distractors, miskey detection
  irt.py          2PL probability, information, MML-EM fit, EAP abilities
  flags.py        rule thresholds -> severity + reasons
  llm.py          offline feedback template + optional LLM adapters
  pipeline.py     analyze(responses, key) -> AnalysisResult
  charts.py       matplotlib PNGs
  report.py       HTML + Excel
  cli.py          demo / generate / analyze
  api.py          optional FastAPI (/health, /analyze)
tests/            69 pytest tests
data/             generated sample CSVs
outputs/, docs/   charts and report produced by the demo
```

## How to run

Requires Python 3.10+ with `numpy pandas scipy matplotlib openpyxl` (and
`fastapi httpx` for the API and its tests).

```bash
python -m itemanalysis demo                 # generate data, analyze, write outputs/
python -m itemanalysis generate --students 1200 --items 40 --seed 1
python -m itemanalysis analyze --responses data/responses.csv --key data/answer_key.csv --out my_report
python -m pytest -q                         # run the tests
uvicorn itemanalysis.api:app --reload       # optional API
```

Input format: `responses.csv` has `student_id` plus one column per item with the
chosen letter (blank = omitted, scored wrong); `answer_key.csv` has `item,key`.

## Measured results from the demo

`python -m itemanalysis demo` (800 students × 30 items, seed 7). The generator
planted: a wrong key on **Q12** (key says B, true answer A), a near-useless item
**Q24** (true *a* = 0.15), and almost-never-chosen distractors on **Q06** and **Q18**.

| Metric | Value |
|---|---|
| KR-20 (= Cronbach's α) | **0.827** |
| SEM (raw score points) | 2.39 (mean 15.3, SD 5.74 out of 30) |
| Mean difficulty *p* / mean corrected r_pbis | 0.511 / 0.336 |
| IRT convergence | converged in 26 EM iterations |
| Recovery of *b* (true vs estimated, 29 non-miskeyed items) | **r = 0.996**, RMSE 0.157 |
| Recovery of *a* | **r = 0.978**, RMSE 0.141 |
| Test information peak | θ ≈ −0.1, I = 6.62 (SE ≈ 0.39) |
| Flags | 1 critical, 1 revise, 6 review, 22 ok |
| Miskeys detected | **Q12 only** (suggested key A = the true key; no false alarms) |
| After correcting Q12's key to A | KR-20 rises 0.827 → **0.840**, no critical items left |

What the tool said about the planted problems:

- **Q12 — critical:** "Possible wrong answer key: the key says B, but strong students
  chose A more often (70% vs 14%)…" r_pbis = −0.16, IRT *a* = −0.51.
- **Q24 — revise:** r_pbis = 0.05, IRT *a* = 0.13, deleting it would raise α to 0.832.
- **Q06 / Q18 — review:** distractor C (0.4%) and D (0.9%) are non-functioning.
  It also flagged Q07 and Q10 (one or two distractors at 3–4%), which were not
  planted but do fall under the 5% rule, and two items at p ≈ 0.20 as very hard.

Charts (produced by the demo run, copied to `docs/`):

| | |
|---|---|
| ![Item map](docs/item_map.png) | ![ICC](docs/icc_curves.png) |
| ![Test information](docs/test_information.png) | ![Recovery](docs/parameter_recovery.png) |

`docs/distractors_Q12.png` shows the miskey: the upper group overwhelmingly picks A,
not the keyed B. The full report is `outputs/report.html` and `outputs/item_analysis.xlsx`.

## Teacher feedback and the optional LLM

Flag reasons are turned into teacher-facing feedback by `OfflineTemplateAdapter`,
which is deterministic and needs no network. `llm.py` also has a `CallableAdapter`
(plug in any function `prompt -> text`) and an `HTTPChatAdapter` for an
OpenAI-style chat endpoint configured by `LLM_API_URL`, `LLM_API_KEY`, `LLM_MODEL`.
**The real LLM path was not called**: no API key was used while building this
project. The tests only check that the callable adapter is wired in and that the
HTTP adapter refuses to start without configuration.

## What is tested / what is not

**Tested (69 pytest tests, ~4 s):**

- KR-20 against a hand-computed 5×4 example (0.8), α = KR-20 for binary data,
  α on a hand example, α-if-deleted, SEM formula, point-biserial vs `scipy.stats`.
- Scoring (case, whitespace, blanks), upper/lower group sizes, error handling.
- Distractor proportions sum to 1, planted miskey found with the correct suggested
  key, no false miskeys on the demo, a hand-made miskey case, planted NFDs found.
- 2PL maths (P = 0.5 at θ = b, information peak = a²/4 at b), EM convergence,
  parameter recovery thresholds (r_b > 0.95, r_a > 0.85, θ r > 0.85), negative slope
  for the miskey, missing-value handling.
- Flag rules, severity ordering, custom thresholds, deterministic feedback.
- CLI demo and analyze, PNG validity, HTML content, Excel sheet names, FastAPI
  `/health` and `/analyze` (including a 422 on a bad key).

**Not tested / limitations:**

- Only synthetic data; no real exam has been analysed. Real data may need
  more cleaning (multiple marks, extra columns).
- 2PL only — no guessing parameter (3PL), no polytomous models, no DIF analysis,
  no item-fit statistics.
- Estimates use weak priors (strictly marginal MAP); standard errors of item
  parameters are not reported.
- Miskey and flag thresholds are common rules of thumb, not tuned to any
  particular school's policy; they are configurable.
- The real LLM adapter was never called; the FastAPI service was tested only
  with the in-process test client, not deployed.
- The visual quality of the HTML report was checked by eye only.
