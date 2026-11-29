# AI Product Information Collection - FinSight AI

## 1. Product Overview
- **Product name:** FinSight AI - AI-Based Personal Finance Management System
- **One line:** Turns raw bank statements into categorised spending, forecasts, fraud alerts and personalised budgets.
- **Description:** A website (HTML/CSS/JavaScript front end, Python/Flask back end) where registered users import transactions; machine-learning models categorise them, predict future spending, flag unusual charges, simulate what-if scenarios, answer plain-English questions and recommend budgets and savings plans through an interactive dashboard.
- **Category:** AI-powered personal-finance analytics (responsive website with user accounts)
- **Stage:** Working prototype with automated tests and a reproducible evaluation
- **Key differentiators:** confidence-aware categorisation with human-in-the-loop learning, explainable predictions, automatic forecaster selection by backtest, anomaly-cleaned baselines, Monte-Carlo goal planning, fully local and private
- **Vision:** An accessible financial coach that helps everyday users in Pakistan understand and improve their money habits.

## 2. Problem Statement
- **Core problem:** People cannot see where money goes; manual categorisation is tedious and budgets are generic.
- **Who:** Students, young professionals and families who track spending in notebooks, spreadsheets or not at all.
- **Current solutions:** Spreadsheets, bank apps with basic charts, foreign apps that do not understand local merchants.
- **Weaknesses:** Manual effort, no forecasting, no fraud or duplicate detection, no localisation (PKR, Careem, Foodpanda, LESCO, Raast).
- **Why AI:** Bank text is messy and unstructured (needs NLP classification); future spend and unusual charges need statistical learning; budgets need personalisation.
- **Impact of not solving:** Overspending, missed duplicate or fraudulent charges, unmet savings goals.
- **Market size:** To be validated; the target segment is banked smartphone users in Pakistan, a growing base with digital-payment adoption (Raast, Easypaisa, JazzCash).

## 3. Target Users / Customers
- **Primary users:** Students and early-career professionals. **Secondary:** families, freelancers.
- **Paying customer (future):** Individual users via freemium; possible bank partnerships.
- **Technical skill:** Low - upload a CSV, read a dashboard.
- **Needs / pain points:** Automatic categorisation, simple budgets, early warnings, privacy.
- **Roles and permissions:** Each registered user is an owner of a private account and can only ever see their own data (enforced on every request). Planned: a read-only viewer role for family members.
- **Geography:** Pakistan first (PKR); currency is configurable.

## 4. Product Goals and Objectives
- **Primary goals:** accurate auto-categorisation, useful forecasts, trustworthy alerts, actionable budgets.
- **User outcomes:** less manual work, fewer surprises, progress toward savings goals.
- **Success criteria / KPIs (measured on synthetic data in `reports/evaluation.md`):** categoriser accuracy >= 95% (achieved ~98%); accuracy on unseen merchants >= 60% (achieved ~68%); anomaly F1 >= 0.90 (achieved ~0.94 mean); forecast beats naive baseline at category level (achieved); dashboard loads in under 5 s.
- **Timeline:** 13-week project; see section 20 for the must/should/nice split.

## 5. Competitors and Existing Solutions
- **Competitors:** Mint-style apps (US-centric), YNAB, Wallet by BudgetBakers, bank-app spending charts.
- **Gaps:** weak local-merchant understanding, little explainability, limited forecasting, cloud-only data handling.
- **Alternatives / current behaviour:** Excel sheets, notebooks, mental tracking.
- **Differentiation:** private per-user accounts, explainable AI, human-in-the-loop learning, Pakistani merchant coverage.
- **Competitive risks:** large players adding localisation; bank-provided analytics.

## 6. Core Features and Functional Requirements
| Feature | Trigger / input | Processing | Output / failure behaviour |
|---|---|---|---|
| Statement import | CSV upload (flexible columns, debit/credit, DR/CR, many date formats) | Parse, validate, skip duplicates, classify | Stored transactions plus a report of what was understood; clear error for unusable files |
| AI categorisation | Any new transaction | TF-IDF + classifier + correction memory | Category + confidence; below 60% goes to review queue |
| Review and learning | User edits categories | Save labels, retrain | Updated model, immediate effect |
| Forecast | Page open / new data | Backtest 7 models, pick best | 3-month forecast with 80% intervals; error if < 4 months of data |
| Anomaly detection | New data | Robust z, duplicates, new merchant, Isolation Forest | Flagged rows with reason and severity |
| Budget advisor | Savings target slider | Needs/wants optimisation | Budget table, month-end projection, status |
| Goal planner | Goal inputs | Monte-Carlo on past surplus | Probability and required monthly saving |
| What-if simulator | Sliders for category cuts / income change / goal | Recompute 6-month average behaviour | Savings, rate and months-to-goal before vs after |
| Ask Finance AI | Plain-English question | Intent and entity extraction, answers computed from data | Numeric answer with table; optional LLM phrasing; help text if not understood |
| Insights and health score | Always | Rules over cleaned history | Plain-English notes, 0-100 score |
**Status:** all features implemented and tested.

## 7. User Workflow / User Journey
1. Open app (no login in prototype); demo data is generated on first run, or the user imports a CSV.
2. Statement is auto-categorised; low-confidence rows appear in the review queue.
3. User reviews Overview: income vs spending, category breakdown, insights, health score.
4. User checks the Forecast, Anomalies and Budget pages, sets a savings target and goals.
5. Alerts: at-risk and over-budget categories, and high-severity anomalies, are shown on the dashboard.
6. User corrects categories; the model retrains and improves.

## 8. AI Functionality
- **Usage points:** categorisation, explanation, forecasting, anomaly detection, goal simulation.
- **Capability types:** text classification, time-series regression, unsupervised outlier detection, simulation.
- **Inputs / outputs:** transaction text and amounts -> category, confidence, forecast, flags, probabilities.
- **Decisions:** the AI suggests; it never moves money. Predictions under 60% confidence require human approval.
- **Uncertainty handling:** calibrated probabilities, review queue, prediction intervals, reasons for every flag.
- **Human-in-the-loop:** yes - corrections become training labels and instant memory.

## 9. AI Models and Providers
- **Models:** Logistic Regression, calibrated Linear SVM, Complement Naive Bayes (best chosen by 5-fold CV) on TF-IDF features plus a generic-word lexicon and amount features; Isolation Forest; Ridge and Gradient Boosting regressors plus statistical forecasters.
- **Providers:** scikit-learn running locally for all core AI. Optional: an Anthropic language model can rephrase already-computed answers when the user supplies an API key; it receives only that answer's facts.
- **Rationale:** small data, need for speed, explainability and privacy favour classical ML over large models.
- **Fine-tuned / embeddings / vector DB / RAG / agents:** none. The optional language-model step is grounded generation: it may only restate facts computed by the app.
- **Latency:** categorisation in milliseconds per row; full analytics in a few seconds.
- **Accuracy targets:** see section 4. **Fallbacks:** moving average if history is short; user memory overrides the model; the assistant falls back to computed text if the language model is unavailable.

## 10. Data and Knowledge Sources
- **Sources:** user-imported bank-statement CSVs; a built-in synthetic generator for demo and evaluation.
- **Types:** tabular (date, text, amount). **Modality:** text + numeric.
- **Processing / storage:** cleaned on import, stored in SQLite, indexed by date and category.
- **Freshness:** updated whenever the user imports. **Ownership:** the user. **Volume:** thousands of rows per user.

## 11. System Architecture and Technical Stack
- **Language:** Python 3.10+ (back end), JavaScript (front end). **Frontend:** server-rendered HTML templates, hand-written responsive CSS, vanilla JavaScript and Chart.js (bundled, works offline). **Backend:** Flask website + JSON REST API over the `finance_ai` engine.
- **ML:** scikit-learn, NumPy, pandas. **Database:** SQLite. **Storage:** local files (joblib model).
- **Hosting:** `python run.py` locally; `gunicorn wsgi:app` for production on any small VM or PaaS (Render, Railway, PythonAnywhere). Set `FINSIGHT_SECRET` and `FINSIGHT_HTTPS=1` when hosting.
- **Auth:** username + password (hashed with Werkzeug/scrypt), server-side signed sessions, CSRF tokens on every state-changing request, login throttling. **Cache:** per-user analytics cached until that user's data changes. **Queues:** not needed at this scale. **Monitoring:** test suites and evaluation script.
- **Architecture:** Browser (HTML/CSS/JS + Chart.js) <-> Flask routes and JSON API <-> per-user store (SQLite database + personal copy of the categoriser) <-> `finance_ai` engine: importer -> categoriser -> anomaly detector -> cleaned history -> forecaster, budget advisor, what-if, assistant.

## 12. Database and Data Model
- **Entities:** `transactions` (id, date, description, amount, category, confidence, label_source), `budgets` (category, monthly_limit), `goals` (name, target, saved, deadline).
- **Relationships:** budgets keyed by category; goals independent; transactions carry label provenance (demo / user / model).
- **Technology:** SQLite with indexes on date and category. **Retention:** until the user deletes. **Backups:** copy the `.db` file.
- **AI-used data:** transactions with trusted labels (demo or user-verified).

## 13. Security (Optional)
- **Accounts:** passwords are hashed (never stored in plain text); sessions are signed, HttpOnly, SameSite=Lax (Secure over HTTPS); sessions rotate on login; open-redirect protection; login throttling after repeated failures.
- **Web attacks:** CSRF token required on every POST/PUT/DELETE; strict Content-Security-Policy (no inline scripts); all user-supplied text is HTML-escaped in the browser; parameterised SQL prevents injection; uploads limited to 5 MB and validated.
- **Data isolation:** every user has a separate database file and model; every API call is scoped to the logged-in user (tested: one user cannot read or modify another's transactions).
- The optional language-model API key is read from an environment variable and never stored.
- Planned: encryption at rest, e-mail verification and password reset, audit log, role-based sharing.

## 14. Privacy and Data Handling (Optional)
- Data collected: only what the user imports. Purpose: analytics. Stored locally. No third-party sharing by default; if the user enables optional language-model phrasing, only the facts of the single answer being phrased are sent, never the statement.
- User can delete or reset all data in Settings. Planned: consent screen and privacy notice for hosted deployment.

## 15. Performance and Scalability
- Expected scale: a small number of concurrent users, each with up to tens of thousands of transactions; per-user analytics are computed once and cached until the data changes.
- Growth path: move to PostgreSQL, add incremental training, background workers for retraining, and a multi-user API layer.

## 16. Testing and Quality Assurance
- 95 automated tests (pytest): data generation, database, statement parsing, categoriser quality, forecasting contract, anomaly quality, budget and what-if logic, assistant answers verified against pandas, import, de-duplication and learning flow, and 21 website tests covering registration, login, CSRF, brute-force lockout, open-redirect protection, per-user data isolation and every API endpoint.
- AI evaluation: held-out and cross-validated metrics; unseen-merchant stress test with calibration; ablation study; five-dataset anomaly benchmark; rolling-origin forecast backtest.
- Front-end check: a simulated browser opens every page of the running site, executes the real JavaScript, uploads a CSV, moves sliders and fails on any script error (46 checks). Release criterion: all tests pass and metrics meet section 4.

## 17. Business / Value Proposition (Optional)
- **Value:** saves manual effort, reveals waste (subscriptions, duplicates), improves savings.
- **Revenue model (future):** freemium with premium forecasting and multi-account features. Partnerships with banks or fintechs.
- **Adoption drivers:** local relevance, privacy, zero setup.

## 18. Future Roadmap
- Bank-specific PDF parsers, receipt OCR, mobile app, multi-currency.
- LSTM/Prophet forecasters once more history exists, personalised savings nudges, a fully generative conversational assistant.
- Multi-user accounts, family budgets, bank API integrations.

## 19. Team and Ownership
- **Product / development / AI / data / infrastructure owner:** Zain (student project, Department of Artificial Intelligence).
- **Approval authority:** course instructor. **Vendors:** none.

## 20. Final Requirements Summary
- **Must-have:** website with registration and login, import, categorisation with confidence, dashboard, forecast, anomaly detection, budgets, per-user storage.
- **Should-have:** review queue and retraining, explainability, goal planner, what-if simulator, plain-English assistant, recurring-payment detection, health score.
- **Nice-to-have:** e-mail verification and password reset, bank integrations, receipt OCR, installable mobile app.
- **Out of scope:** moving money, investment advice, cloud sync.
- **Critical technical:** Python, reproducible evaluation, automated tests.
- **Critical business:** privacy by default, no external data sharing.
- **Critical AI:** confidence-aware predictions, human override, honest reporting of limits.
- **Major risks:** limited real-world data; format differences across banks; forecast noise on short history.
- **Dependencies:** Flask, scikit-learn, pandas, Chart.js.
- **Assumptions:** users can export CSV statements; to be validated with real statements.
- **Clarifications needed:** target banks for parsers; whether to add multi-user support.
