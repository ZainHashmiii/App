# FinSight AI - an AI-powered personal finance website

A full website (HTML, CSS, JavaScript front end + Python/Flask back end) with user accounts. Import a bank statement and it
**categorises every transaction, forecasts spending, catches suspicious charges, builds a budget around real habits, simulates
"what if I cut X?", and answers questions in plain English.**

```
pip install -r requirements.txt
python run.py                 # first launch trains the starter AI model (~15 s), then open http://127.0.0.1:5000
python -m pytest -q           # 95 tests
python scripts/evaluate.py    # reproduces every AI metric -> reports/
```

Create an account on the landing page, then click **Load demo data** (18 months of realistic transactions) or import your own CSV.

## Pages

| Page | What it does |
|---|---|
| Landing / Register / Log in | Public pages; accounts with hashed passwords |
| Overview | KPIs, income vs spending, category breakdown, AI insights, health score, top merchants, recurring payments |
| Ask AI | Chat in plain English; every number is computed from your data |
| Transactions | Flexible CSV import, review queue (human-in-the-loop), search/filter/export, "try the AI" with word-level explanation |
| Forecast | 3-month forecast with 80% range and a model leaderboard |
| Anomalies | Flagged charges on a log-scale chart, each with a reason and severity |
| Budget & Goals | Smart budget, mid-month progress, goal planner (Monte Carlo), what-if simulator |
| Model Lab | Model comparison, confusion matrix, unseen-merchant stress test, calibration chart, explainability |
| Settings | Retrain, export, delete your data |

## The AI engine (`finance_ai/`)

| Module | Technique |
|---|---|
| `ingest.py` | Header synonyms, debit/credit & `DR/CR` parsing, multi-format dates, summary-row removal |
| `categorizer.py` | Char + word TF-IDF, 3 competing classifiers picked by CV, generic-word lexicon, amount features, sign gating, calibrated confidence, correction memory, occlusion explanations |
| `forecast.py` | 7 forecasters in a rolling-origin backtest, automatic winner, 80% intervals |
| `anomaly.py` | Robust z-score per merchant + duplicate rule + new-merchant rule + Isolation Forest |
| `budget.py` | Needs-vs-wants budgets, spending-rhythm projection, what-if, Monte-Carlo goals, health score |
| `assistant.py` | Rule-based NLU -> answers computed from data (optional LLM phrasing) |
| `insights.py`, `pipeline.py`, `db.py`, `data_gen.py` | Summaries, recurring payments, import & retraining, SQLite layer, synthetic PKR data |

## Architecture

```
Browser (HTML + CSS + vanilla JS + Chart.js)
   |  fetch() JSON, CSRF token on every write
Flask: pages.py (HTML) | api.py (JSON REST) | auth.py (accounts, sessions, CSRF) | store.py (per-user data, caches)
   |
data/users/<id>/finance.db + categorizer.joblib      (one private database and model copy per user)
   |
finance_ai/  (the AI engine above)
```

## Security

Passwords hashed (never stored); signed HttpOnly SameSite sessions (Secure over HTTPS) rotated at login; CSRF token required on every
POST/PUT/DELETE; strict Content-Security-Policy (no inline scripts); all user text HTML-escaped in the browser; parameterised SQL;
5 MB upload limit; open-redirect protection; login throttling; every API call scoped to the logged-in user (tested: users cannot read
or change each other's data). Not yet included: e-mail verification, password reset, encryption at rest.

## Measured AI results (synthetic data - see `reports/evaluation.md`)

* **Categoriser, normal test:** about 98% accuracy; confident predictions (>= 60%) cover about 97% of transactions at about 100% accuracy.
* **Stress test (merchants never seen):** about 68% accuracy. Ablation: plain TF-IDF 23% -> + generic-word lexicon 58% -> + amount
  features 67%. Brand-only unseen names stay hard; the review queue and correction memory handle them.
* **Anomaly detection:** mean precision about 94%, recall about 94% over five independent datasets.
* **Forecasting:** about 39% weighted MAPE per category vs 49% for "same as last month". On total spend the naive baseline is
  competitive (15% vs 13-16% error); the leaderboard shows this openly.

**Honest limits:** data is synthetic and anomalies are injected; ~17 months of history makes forecast ranges wide; the front-end checks
use a simulated browser (jsdom) - open the site in a real browser to judge the visual design.

## Deploying

```
export FINSIGHT_SECRET="a-long-random-string"     # keeps sessions valid across restarts
export FINSIGHT_HTTPS=1                            # when served over HTTPS
gunicorn wsgi:app --preload --workers 2 --timeout 120
```
Works on any small VM or platform such as Render or PythonAnywhere (a `Procfile` is included). Login throttling is per process; add a
shared store (for example Redis) if you run many workers. Optional: set `ANTHROPIC_API_KEY` to let a language model rephrase the
assistant's computed answers (only that answer's facts are sent; untested against a live key in development).

## Layout

```
run.py, wsgi.py, Procfile       entry points
website/                        Flask app: api.py, auth.py, pages.py, store.py, templates/, static/ (css, js, Chart.js)
finance_ai/                     the AI engine
tests/                          95 pytest tests + tests/frontend (simulated-browser check)
scripts/evaluate.py             reproducible evaluation
reports/                        evaluation.md, metrics.json, confusion_matrix.png
docs/PROPOSAL.md, docs/VIVA_QA.md
```
