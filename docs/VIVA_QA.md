# FinSight AI - How It Works, and What Your Teacher Might Ask

> **Academic honesty first.** Follow your course's rules about AI assistance and be upfront about how you used it.
> More importantly, make sure you can explain every part below in your own words. This guide is written to help you do that.

---

## 1. The 60-second pitch

"FinSight AI turns a raw bank statement into financial insight. It automatically categorises transactions using
machine learning, tells me how confident it is, and sends uncertain ones to me for review so it keeps learning.
It forecasts my spending for the next three months, flags suspicious or duplicate charges, builds a budget that
protects my essentials, simulates what-if scenarios, and answers questions like 'why did my spending go up?' in
plain English. Everything runs locally, so my financial data stays private. I tested every part, including a hard
test on merchants the model has never seen."

---

## 2. The big picture

```
Bank CSV --> ingest.py (understand columns, dates, DR/CR, skip duplicates)
         --> categorizer.py (AI: category + confidence)  --> review queue --> your corrections --> retrain
         --> SQLite database
         --> anomaly.py (flag odd charges)  --> "clean" history (flags removed)
                                                   |--> forecast.py (next 3 months)
                                                   |--> budget.py   (budgets, what-if, goals, health score)
                                                   '--> insights.py (subscriptions, plain-English notes)
         --> assistant.py (answers questions by querying all of the above)
         --> website (Flask routes + JSON API) <--> browser (HTML/CSS/JavaScript + Chart.js), 8 pages, user accounts
```

---

## 3. How each part works (in simple words)

**Importing a statement.** Banks all format CSVs differently. The importer finds the date, description and amount columns by
name, handles separate Debit/Credit columns and values like "Rs. 1,200 DR", reads dd/mm/yyyy dates, and ignores rows like
"Total". It skips rows already stored so importing twice does not double-count, and shows a report of what it understood.

**Categorising transactions.** Bank text is messy ("POS PURCHASE IMTIAZ SUPER MARKET LHR REF123"). I first clean it
(lower-case, remove numbers and noise words). Then TF-IDF turns text into numbers: it gives high weight to distinctive
pieces ("imtiaz") and low weight to common ones. I use *character* n-grams (pieces of 2-5 letters, which survive typos and
variations) plus *word* n-grams. A linear classifier then picks the category. Three classifiers compete (Logistic
Regression, calibrated Linear SVM, Complement Naive Bayes); the best by cross-validated macro-F1 wins.
Two extra ingredients help with brand-new merchants: a **generic-word lexicon** (words like pharmacy, petrol, tuition
map to categories) and **amount features** (the sign and size of the amount, e.g. Rs 80 is a metro ride, not rent).
A **sign rule** says money out can never be Income and money in can only be Income or Transfers.

**Confidence and the review queue.** The model outputs probabilities. If the top one is under 60%, the transaction goes to a
review queue. When I correct it, the correction is remembered instantly (exact-match memory) and also used to retrain.
This is called *human-in-the-loop*.

**Explaining a prediction.** Occlusion: remove one word at a time and see how much the confidence drops. The words that cause
the biggest drop are the reasons. It works with any model and is easy to explain.

**Forecasting.** Seven forecasters compete: naive (same as last month), 3-month moving average, exponential smoothing,
seasonal blend, Ridge regression, Gradient Boosting, and an ensemble. Ridge and Gradient Boosting are trained across all
categories at once using normalised past values and month-of-year. They compete in a **rolling-origin backtest**: train on
months 1..t, predict month t+1, move forward, repeat. The one with the lowest weighted MAPE forecasts the future. The 80%
range comes from the winner's past backtest errors and widens with the horizon.

**Anomaly detection.** Four signals: (1) a robust z-score (median and MAD of log-amounts) against the merchant's own
history, falling back to its category; (2) duplicate charges (same merchant and amount within 2 days); (3) a first-seen
merchant with an unusually large charge; (4) Isolation Forest as supporting evidence. Each flag comes with a reason and a
severity. Utility bills use a stricter threshold because they swing with the seasons.

**Why remove anomalies before forecasting?** A single fraudulent Rs 90,000 charge would make "normal spending" look higher
than it is and distort forecasts and budgets.

**Budget advisor.** Essentials keep their usual level plus a 5% buffer. Wants (dining, shopping, entertainment) are trimmed only
as much as needed to hit the savings target, down to a floor. Mid-month, it projects month-end spending using each
category's own spending rhythm (rent is paid early; dining is spread out).

**What-if simulator.** Takes the 6-month average behaviour, applies your percentage changes, and recomputes monthly savings,
savings rate and months to reach a goal.

**Goal planner.** Monte-Carlo: it randomly re-samples your own past monthly surpluses 5,000 times to estimate the chance of
reaching a goal by the deadline.

**Financial health score (0-100).** 40 points savings rate (full marks at 20%), 20 spending stability, 20 discretionary share
(full marks at 15% of income or less), 20 account hygiene (fewer recent unusual charges).

**Ask Finance AI.** Rule-based language understanding finds the intent (spend, compare, why, forecast...), the time period
("last month", "September") and the category or merchant. The answer is **computed from your data** by the same engines,
so numbers cannot be hallucinated. Optionally, a language model can reword the computed answer if you set an API key.

---

## 4. Our measured results (be ready to quote these exactly)

| What | Result |
|---|---|
| Categoriser, normal held-out test | about 98% accuracy |
| Auto-accepted predictions (confidence >= 60%) | about 97% of transactions at about 100% accuracy |
| Categoriser on **merchants never seen** | about 68% accuracy (plain TF-IDF alone: 23%) |
| Anomaly detection | mean precision about 94%, mean recall about 94% (5 datasets) |
| Forecast, per-category error (wMAPE) | about 39% vs 49% for "same as last month" |
| Forecast, total monthly spend error | 13-16%; naive baseline 15% (competitive!) |
| Automated tests | 95 passing (+ 46 simulated-browser checks) |

**All of this is on synthetic data.** Say so before anyone asks.

---

## 5. Questions your teacher might ask (with answers)

### The idea and the data
**Q1. What problem does your project solve?**
People do not know where their money goes, manual categorisation is tedious, and generic apps do not understand local merchants.
FinSight automates categorisation, predicts future spending, warns about odd charges and gives personalised budgets.

**Q2. Where did your data come from? Is it real?**
It is synthetic: I generate 18 months of realistic transactions with Pakistani merchants and PKR amounts, with seasonal
patterns, noise and deliberately injected anomalies. I chose that because real statements are private and unlabelled. The
trade-off is that the scores show the system works, not that real data will score identically. The importer is built to
read real bank CSVs so I can test on my own statement.

**Q3. Why synthetic data rather than a public dataset?**
Public transaction datasets are mostly Western and lack Pakistani merchants; I also needed *known* injected anomalies to
measure detection accuracy, which real data cannot provide.

### The AI choices
**Q4. Why not deep learning or an LLM for categorisation?**
Only hundreds of short labelled texts; linear models on TF-IDF are fast, accurate, explainable and need no GPU or external
service. Deep models would overfit and cost privacy and speed. An LLM is used only optionally to rephrase answers.

**Q5. What is TF-IDF? Why character n-grams?**
TF-IDF weights a term by how often it appears in a document and how rare it is across all documents, so distinctive words
count more. Character n-grams capture sub-word patterns, so "KHAADI", "Khaadi Lahore" and a typo still look similar.

**Q6. Why three classifiers? How did you choose?**
They are cheap to compare. I cross-validate each and pick the best macro-F1. Macro-F1 averages F1 across categories so small
classes count equally; accuracy alone can hide poor performance on rare categories.

**Q7. What does the confidence score mean? Why 60%?**
It is the model's predicted probability for its top choice. Calibration checks whether it is honest: among predictions made
at about 90% confidence, about 90% should be right. 60% is a threshold trading coverage against accuracy: higher means
more human review but fewer mistakes. It is configurable.

**Q8. How does explainability work? Why not SHAP or LIME?**
Occlusion: remove each word and measure the confidence drop. It is model-agnostic, simple to explain, and fast. SHAP and LIME
are heavier and I did not need them; they would be a sensible extension.

**Q9. How does the system learn after deployment?**
Human-in-the-loop. Corrected transactions become trusted labels, are remembered instantly through an exact-match memory,
and are included when the model retrains.

### Evaluation (the questions that separate good projects)
**Q10. Is 98% accuracy real?**
On a random split of synthetic data, yes, but that test is easy because the same merchants appear in training and testing.
So I added a stress test where every test merchant is hidden during training (group cross-validation). Accuracy there is about
68%, which is the more honest number for brand-new merchants.

**Q11. What did you do about that weak spot?**
Ablation study: plain TF-IDF got 23% on unseen merchants. Adding a generic-word lexicon raised it to about 58%, and adding amount
features to about 67%. Anything still uncertain goes to the review queue, and calibration shows how much to trust confidence.

**Q12. How did you avoid data leakage?**
Stratified splits and cross-validation for classification, group cross-validation by merchant for the stress test, and a
rolling-origin backtest for forecasting so the model never sees the future. Forecasts also train only on complete past months.

**Q13. What is calibration / ECE?**
Calibration asks whether stated confidence matches real accuracy. Expected calibration error is the average gap between them
across confidence bins; 0 would be perfect. Mine is low on both the normal test and the unseen-merchant test.

**Q14. Precision vs recall for anomalies. Which matters?**
Precision: of what I flagged, how much was truly odd. Recall: of the truly odd, how much I caught. For fraud, recall matters
most (missing fraud is costly), but low precision annoys users, so I report both and use severity levels.

### Forecasting
**Q15. Why not LSTM or Prophet?**
With about 17 monthly points per category, deep models overfit. Simple statistical models plus a pooled ML model are better
suited, and the backtest picks the winner automatically. LSTM or Prophet become reasonable with years of data.

**Q16. Your forecast error looks high. Why?**
Many categories are lumpy (fuel fill-ups, semester fees) so category-level error is naturally high. The total monthly error
is 13-16%. Honestly, on total spend the naive baseline (15%) is competitive. The system shows this in its leaderboard rather
than hiding it. Per category, the winner clearly beats naive (39% vs 49%).

**Q17. How are the prediction intervals computed?**
From the winning model's backtest errors: the standard deviation per category times 1.28 (the 80% normal quantile), widened
by the square root of the horizon for later months.

**Q18. What is rolling-origin evaluation and why use it?**
Train on months up to t, predict t+1, then slide forward. Unlike random cross-validation, it never uses the future to predict
the past, which is how forecasting is used in reality.

### Anomalies
**Q19. How do you detect anomalies?**
Four signals: robust z-score against the merchant's own history, duplicate detection, first-seen big-ticket merchants, and an
Isolation Forest as supporting evidence. Fusing them gives better precision than any single signal, and each flag has a reason.

**Q20. Why median and MAD instead of mean and standard deviation?**
Outliers distort the mean and standard deviation, which would hide the very anomalies we want. Median and MAD are robust.

### The assistant
**Q21. Is the chatbot ChatGPT? Can it hallucinate?**
No. Intent and entities are extracted by rules, and answers are computed from my data using the same engines as the website's dashboard.
Numbers cannot be invented. An optional language model can reword the already-computed answer, and it is told to use only
the supplied facts. I verified assistant numbers against direct pandas calculations in the tests.

**Q22. What data is sent to an external service?**
By default, nothing. If the optional feature is enabled, only the facts of the one answer being phrased are sent, never the
statement or database.

### Engineering
**Q23. How did you test it?**
95 automated tests covering parsing, categorisation quality, forecasting, anomalies, budgets, the what-if simulator, the
assistant (checked against pandas), import de-duplication, and the website itself (registration, login, CSRF, lockout, user
isolation, every API endpoint). A simulated browser also opens every page, runs the real JavaScript and clicks through it, and a
reproducible evaluation script that regenerates all metrics.

**Q24. Why SQLite? Will it scale?**
Zero setup, local and private, ideal for one user and tens of thousands of rows. For many users I would move to PostgreSQL and
add authentication.

**Q25. What data structures or algorithms did you pay attention to?**
Hash maps for merchant aggregation and a heap for top-K merchants and top-K anomalies in O(n log k). Indexed SQLite queries.

**Q26. What about security and privacy?**
See Q31-Q36 below: hashed passwords, CSRF tokens, strict Content-Security-Policy, escaped output, per-user data isolation, login
throttling, parameterised SQL and validated uploads. No external calls by default. Future work: encryption at rest, e-mail
verification and password reset.

### Limits and ethics
**Q27. What are the limitations?**
Synthetic data; about 68% on brand-new brand-only merchants (hence the review queue); about 17 months of history makes
forecasts uncertain; injected anomalies are simpler than real fraud; single user; CSV only.

**Q28. Ethical concerns?**
Wrong categories or advice can mislead users, so it shows confidence, explanations and a human review path. It is an
analytics tool, not financial advice, and it never moves money.

**Q29. What would you do next?**
Test on real statements, add PDF parsers, e-mail verification and password reset, an installable mobile version, and try richer
forecasters with more data.

**Q30. Trick question: "Why not just use 100% of the data to train and report that accuracy?"**
That would measure memorisation, not generalisation. Held-out and group-held-out tests estimate how it behaves on data it
has not seen.

### The website
**Q31. How is this a website and how is it built?**
A Flask (Python) server renders HTML pages and exposes a JSON REST API. The browser runs hand-written JavaScript that calls the API
(`fetch`) and draws charts with Chart.js. The AI engine (`finance_ai`) is the same code in both cases; the website is the
delivery layer. Pages: Overview, Ask AI, Transactions, Forecast, Anomalies, Budget & Goals, Model Lab, Settings, plus landing, login
and register.

**Q32. Why Flask and plain JavaScript instead of React or Django?**
The AI engine is Python, so Flask lets the website call it directly with very little code. The interface is a set of data pages
and forms, so vanilla JavaScript is enough, keeps the project easy to explain, and avoids a build step. React or Django would be
reasonable choices for a larger team or product.

**Q33. How does login work? Are passwords safe?**
Passwords are never stored: only a salted hash (Werkzeug's scrypt-based hash) is saved. After login the server stores the user id
in a signed session cookie (HttpOnly, SameSite=Lax, Secure over HTTPS). The session is rotated on login. After 5 failed attempts
the account/IP is locked for a few minutes.

**Q34. How do you stop common web attacks?**
- *SQL injection:* every query is parameterised.
- *XSS:* all user-supplied text (for example bank descriptions) is HTML-escaped before it is shown, and a strict Content-Security-Policy
  blocks inline scripts.
- *CSRF:* every POST/PUT/DELETE needs a secret token from the page; requests without it are rejected (tested).
- *Open redirect:* the `next` parameter after login is only accepted if it is a local path.
- *Bad uploads:* 5 MB limit, CSV parsing only, row limit.

**Q35. How is each user's data kept separate?**
Each user has their own database file and their own copy of the categoriser. Every API call looks up the logged-in user's id from
the session, never from the request, so a user cannot ask for someone else's data. There are tests where a second user tries to
read and modify the first user's transactions and fails.

**Q36. How would you deploy it?**
`gunicorn wsgi:app --preload --workers 2` behind HTTPS on a small VM or a service like Render or PythonAnywhere, with
`FINSIGHT_SECRET` and `FINSIGHT_HTTPS=1` set. The first start trains the starter model (about 15 seconds) and stores it, after
which every new user gets their own copy instantly.

**Q37. What happens for a brand-new user with no data?**
They get a starter AI model trained on built-in labelled data, so categorisation works from day one. Pages show a friendly empty
state with two options: load demo data or import a statement. The forecast needs at least four complete months of history and says so
if it is not available yet.

**Q38. Is the website tested in a real browser?**
It is tested by a simulated browser (jsdom) that loads every page of the running site, executes the real JavaScript, uploads a CSV,
clicks tabs and moves sliders, and fails on any script error. That proves the scripts work; it does not prove the design looks right on
every device, which I checked by opening it in Chrome. (Do this yourself before presenting and tell the truth about what you checked.)

---

## 6. A 5-minute demo script

0. **Sign-up (20 s):** create an account on the landing page, click *Load demo data* (or import your own statement).
1. **Overview (30 s):** show income vs spending, health score, AI insights, recurring payments.
2. **Import (45 s):** upload the sample CSV; point out categories, confidence, duplicates skipped, and the "how the file was understood" box.
3. **Review queue (45 s):** correct a low-confidence row, press save and retrain; explain human-in-the-loop.
4. **Ask Finance AI (60 s):** ask "Why did my spending change last month?" then "What will I spend next month?".
5. **Forecast + Anomalies (60 s):** show the leaderboard (admit the naive baseline is competitive on totals), then a flagged charge with its reason.
6. **Budget + What-if (45 s):** drag the Dining slider, show savings and months-to-goal change.
7. **Model Lab (45 s):** confusion matrix, then the unseen-merchant stress test and calibration chart. Say: "This is the honest number."

## 7. Phrases to avoid
- "It is 98% accurate" (say: "98% on a normal test; about 68% on unseen merchants, with a review queue for the rest").
- "The forecast is very accurate" (say: "better than the baseline per category; totals are within 13-16%").
- "It detects all fraud" (say: "it caught about 94% of injected anomalies; real fraud is more varied").
- "It uses ChatGPT" (say: "answers are computed from data; a language model can optionally rephrase them").
