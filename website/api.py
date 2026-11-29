"""JSON API used by the website's JavaScript. Every endpoint requires login and is scoped to the user's own data."""
from __future__ import annotations

import io
import json
import math
import os
from functools import wraps

import numpy as np
import pandas as pd
from flask import Blueprint, Response, current_app, jsonify, request

from finance_ai import anomaly as A
from finance_ai import budget as B
from finance_ai import db
from finance_ai import insights as I
from finance_ai import pipeline
from finance_ai.assistant import EXAMPLES, FinanceAssistant, llm_available, llm_rephrase
from finance_ai.config import CATEGORIES, CURRENCY, LABEL_MODEL, LABEL_USER, REVIEW_THRESHOLD
from finance_ai.data_gen import generate_transactions

from .auth import current_user_id, login_required

bp = Blueprint("api", __name__)

NO_DATA = {"error": "no_data", "message": "No transactions yet. Load the demo data or import a bank statement."}


# ----------------------------------------------------------------------------- helpers
def sanitize(o):
    """Make anything JSON-safe: numpy -> python, NaN/inf -> None, timestamps/periods -> strings."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [sanitize(v) for v in o]
    if isinstance(o, (pd.Series, pd.Index)):
        return [sanitize(v) for v in o.tolist()]
    if isinstance(o, np.ndarray):
        return [sanitize(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    if isinstance(o, pd.Period):
        return str(o)
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if isinstance(o, pd.DataFrame):
        return sanitize(frame_records(o))
    return o


def ok(**data):
    return jsonify(sanitize(data))


def err(message: str, status: int = 400, code: str = "bad_request"):
    return jsonify(error=code, message=message), status


def frame_records(df: pd.DataFrame | None) -> list[dict]:
    if df is None or len(df) == 0:
        return []
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%Y-%m-%d")
        elif isinstance(d[c].dtype, pd.PeriodDtype):
            d[c] = d[c].astype(str)
        elif d[c].dtype == object:
            d[c] = d[c].map(lambda v: v.isoformat() if hasattr(v, "isoformat") else (str(v) if isinstance(v, pd.Period) else v))
    return json.loads(d.to_json(orient="records"))


def frame_table(df: pd.DataFrame | None) -> dict | None:
    if df is None or len(df) == 0:
        return None
    recs = frame_records(df)
    cols = list(df.columns)
    return {"columns": [str(c) for c in cols], "rows": [[r.get(c) for c in cols] for r in recs]}


def store():
    return current_app.extensions["store"]


def uid() -> int:
    return int(current_user_id())


def with_data(fn):
    @wraps(fn)
    def wrapper(*a, **k):
        an = store().analytics(uid())
        if an is None:
            return jsonify(NO_DATA), 409
        return fn(an, *a, **k)
    return wrapper


def num(body: dict, key: str, default=0.0, lo=-1e12, hi=1e12) -> float:
    try:
        v = float(body.get(key, default))
    except (TypeError, ValueError):
        v = float(default)
    return min(max(v, lo), hi)


# ----------------------------------------------------------------------------- status & data management
@bp.get("/status")
@login_required
def status():
    an = store().analytics(uid())
    return ok(has_data=an is not None, n=0 if an is None else len(an["df"]),
              as_of=None if an is None else an["as_of"], llm_available=llm_available(),
              categories=CATEGORIES, currency=CURRENCY, review_threshold=REVIEW_THRESHOLD,
              forecast_ready=bool(an and an["fc"] is not None))


@bp.post("/demo/load")
@login_required
def demo_load():
    dbp = store().db_path(uid())
    store().ensure_user(uid())
    if len(db.load_transactions(dbp)):
        return err("You already have data. Clear it first if you want the demo data.", 409, "has_data")
    demo = generate_transactions(seed=42).drop(columns=["injected_anomaly"])
    db.insert_transactions(demo, dbp, label_source="demo")
    return ok(loaded=len(demo))


@bp.post("/data/clear")
@login_required
def data_clear():
    store().clear_user_data(uid())
    return ok(cleared=True)


@bp.get("/transactions/export")
@login_required
def export_csv():
    df = db.load_transactions(store().db_path(uid()))
    out = df[["date", "description", "amount", "category", "confidence", "label_source"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return Response(out.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=finsight_transactions.csv"})


# ----------------------------------------------------------------------------- overview
@bp.get("/overview")
@login_required
@with_data
def overview(an):
    df, clean, det, as_of, fc = an["df"], an["clean"], an["det"], an["as_of"], an["fc"]
    ms = I.monthly_summary(df)
    months = [str(m) for m in ms.index]
    sel = request.args.get("month", months[-1])
    sel = sel if sel in months else months[-1]
    cur = pd.Period(sel)
    row = ms.loc[cur]
    prev = ms.loc[cur - 1] if (cur - 1) in ms.index else None
    hs = B.health_score(clean, as_of, det)
    m_df = df[(df["amount"] < 0) & (df["date"].dt.to_period("M") == cur)]
    by_cat = (-m_df.groupby("category")["amount"].sum()).sort_values(ascending=False)
    nxt = None if fc is None else float(fc[fc["month"] == fc["month"].min()]["forecast"].sum())
    tm = I.top_merchants(df[df["date"].dt.to_period("M") == cur], 5)
    rec = I.detect_recurring(clean)
    return ok(months=months, selected=sel, as_of=as_of,
              partial=bool(cur == as_of.to_period("M") and as_of.day < cur.days_in_month), as_of_day=as_of.day,
              kpi={"income": row["income"], "expense": row["expense"], "net": row["net"], "savings_rate": row["savings_rate"],
                   "income_delta": None if prev is None else row["income"] - prev["income"],
                   "expense_delta": None if prev is None else row["expense"] - prev["expense"]},
              health=hs,
              monthly={"months": months, "income": ms["income"], "expense": ms["expense"], "net": ms["net"]},
              categories=[{"category": c, "spent": v} for c, v in by_cat.items()],
              insights=I.generate_insights(clean, as_of, anomalies=det, forecast_total=nxt),
              top_merchants=frame_records(tm),
              recurring=frame_records(rec.assign(next_expected=rec["next_expected"].dt.strftime("%Y-%m-%d"))
                                      if len(rec) else rec))


# ----------------------------------------------------------------------------- transactions
@bp.get("/transactions")
@login_required
def transactions():
    df = db.load_transactions(store().db_path(uid()))
    cats = [c for c in request.args.get("category", "").split(",") if c]
    if cats:
        df = df[df["category"].isin(cats)]
    q = request.args.get("q", "").strip()
    if q:
        df = df[df["description"].str.contains(q, case=False, na=False, regex=False)]
    df = df.sort_values(["date", "id"], ascending=False)
    per = int(min(max(int(request.args.get("per_page", 25) or 25), 5), 100))
    page = max(int(request.args.get("page", 1) or 1), 1)
    total = len(df)
    chunk = df.iloc[(page - 1) * per: page * per]
    return ok(total=total, page=page, per_page=per, pages=max(1, math.ceil(total / per)),
              rows=frame_records(chunk[["id", "date", "description", "amount", "category", "confidence", "label_source"]]))


@bp.post("/import")
@login_required
def import_csv():
    f = request.files.get("file")
    if f is None or not f.filename:
        return err("Choose a CSV file first.")
    raw_bytes = f.read()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
    try:
        raw = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    except Exception:
        return err("That file could not be read as a CSV.")
    if len(raw) > 50000:
        return err("File has too many rows (limit 50,000).")
    pos = request.form.get("positive_means_expense", "").lower() in ("1", "true", "on", "yes")
    try:
        res, info = pipeline.import_transactions(raw, store().model(uid()), store().db_path(uid()), pos)
    except ValueError as exc:
        return err(str(exc))
    rep = info["ingest"]
    shown = res.head(100)
    cols = [c for c in ["date", "description", "amount", "category", "confidence", "needs_review"] if c in shown]
    return ok(imported=info["imported"], duplicates_skipped=info["duplicates_skipped"], dropped=rep.dropped,
              dropped_reasons=rep.dropped_reasons, needs_review=info["needs_review"], mapping=rep.mapping,
              date_format=rep.date_format, warnings=rep.warnings, rows=frame_records(shown[cols]))


@bp.get("/review")
@login_required
def review_queue():
    df = db.load_transactions(store().db_path(uid()))
    q = df[(df["label_source"] == LABEL_MODEL) & (df["confidence"] < REVIEW_THRESHOLD)].sort_values("date", ascending=False)
    return ok(total=len(q), categories=CATEGORIES,
              rows=frame_records(q.head(200)[["id", "date", "description", "amount", "category", "confidence"]]))


@bp.post("/review")
@login_required
def review_save():
    body = request.get_json(silent=True) or {}
    items = body.get("corrections")
    if not isinstance(items, list) or not items:
        return err("No corrections supplied.")
    dbp = store().db_path(uid())
    valid_ids = set(db.load_transactions(dbp)["id"].astype(int))
    n = 0
    for it in items[:500]:
        try:
            tid, cat = int(it["id"]), str(it["category"])
        except (KeyError, TypeError, ValueError):
            continue
        if tid in valid_ids and cat in CATEGORIES:
            db.update_category(tid, cat, dbp, label_source=LABEL_USER)
            n += 1
    store().retrain(uid())
    return ok(updated=n)


@bp.post("/retrain")
@login_required
def retrain():
    body = request.get_json(silent=True) or {}
    store().retrain(uid(), full=bool(body.get("full")))
    return ok(retrained=True)


@bp.post("/predict")
@login_required
def predict():
    body = request.get_json(silent=True) or {}
    desc = str(body.get("description", "")).strip()[:200]
    if not desc:
        return err("Type a description first.")
    amt = num(body, "amount", 0.0) or None
    m = store().model(uid())
    p = m.predict([desc], [amt]).iloc[0]
    ex = m.explain(desc, amt)
    return ok(category=p["category"], confidence=p["confidence"], top3=p["top3"], needs_review=bool(p["needs_review"]),
              from_memory=bool(p["from_memory"]), explanation=frame_records(ex))


# ----------------------------------------------------------------------------- forecast & anomalies
@bp.get("/forecast")
@login_required
@with_data
def forecast(an):
    from finance_ai import forecast as F
    fc, board, best = an["fc"], an["board"], an["best"]
    if fc is None:
        return ok(ready=False, message="I need at least 4 complete months of history to forecast. " + (an["forecast_error"] or ""))
    tot = fc.groupby("month")[["forecast", "lo", "hi"]].sum()
    hist = F.monthly_matrix(F.complete_months(an["clean"], an["as_of"])).sum(axis=1)
    first = fc[fc["month"] == fc["month"].min()].sort_values("forecast", ascending=False)
    return ok(ready=True, best=best,
              history={"months": [str(m) for m in hist.index], "values": hist.values},
              forecast={"months": [str(m) for m in tot.index], "forecast": tot["forecast"], "lo": tot["lo"], "hi": tot["hi"]},
              next_month=str(first["month"].iloc[0]), categories=frame_records(first[["category", "forecast", "lo", "hi"]]),
              leaderboard=frame_records(board))


@bp.get("/anomalies")
@login_required
@with_data
def anomalies(an):
    det = an["det"]
    flagged = det[det["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    ex = det[det["amount"] < 0]
    cols = ["date", "description", "amount", "category", "anomaly_level", "anomaly_reason", "anomaly_score"]
    return ok(count=len(flagged), high=int((flagged["anomaly_level"] == "High").sum()), value=-flagged["amount"].sum(),
              points=[{"date": r.date.strftime("%Y-%m-%d"), "spend": -r.amount, "flagged": bool(r.is_anomaly),
                       "description": r.description, "reason": r.anomaly_reason} for r in ex.itertuples()],
              top=frame_records(A.top_anomalies(det, 10)[cols]), all=frame_records(flagged[cols]))


# ----------------------------------------------------------------------------- budget, what-if, goals
@bp.get("/budget/suggest")
@login_required
@with_data
def budget_suggest(an):
    target = min(max(float(request.args.get("target", 0.2) or 0.2), 0.0), 0.6)
    table, summ = B.suggest_budgets(an["clean"], an["as_of"], savings_target=target)
    saved = db.load_budgets(store().db_path(uid()))
    progress = B.month_progress(an["df"], saved, an["as_of"]) if saved else None
    return ok(rows=frame_records(table), summary=summ, saved=saved, progress=frame_records(progress),
              as_of_day=an["as_of"].day)


@bp.post("/budget/save")
@login_required
def budget_save():
    body = request.get_json(silent=True) or {}
    raw = body.get("budgets")
    if not isinstance(raw, dict) or not raw:
        return err("No budgets supplied.")
    clean = {}
    for k, v in raw.items():
        if k in CATEGORIES:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if f >= 0 and not math.isinf(f) and not math.isnan(f):
                clean[k] = f
    if not clean:
        return err("No valid budgets supplied.")
    db.save_budgets(clean, store().db_path(uid()))
    return ok(saved=len(clean))


@bp.get("/whatif/base")
@login_required
@with_data
def whatif_base(an):
    base = B.what_if(an["clean"], an["as_of"])
    cats = base["by_category"].sort_values("before", ascending=False).head(8)
    return ok(categories=frame_records(cats), income=base["income"], savings=base["base_savings"], rate=base["base_rate"])


@bp.post("/whatif")
@login_required
@with_data
def whatif(an, ):
    body = request.get_json(silent=True) or {}
    cuts = {k: float(v) for k, v in (body.get("cuts") or {}).items() if k in CATEGORIES and isinstance(v, (int, float))}
    goal = num(body, "goal_target", 0.0, 0, 1e9)
    res = B.what_if(an["clean"], an["as_of"], cuts, num(body, "income_change", 0.0, -90, 200),
                    goal_target=goal or None, goal_saved=num(body, "goal_saved", 0.0, 0, 1e9))
    return ok(**{k: v for k, v in res.items() if k != "by_category"}, by_category=frame_records(res["by_category"]))


@bp.post("/goal/plan")
@login_required
@with_data
def goal_plan(an):
    body = request.get_json(silent=True) or {}
    plan = B.goal_plan(num(body, "target", 100000, 1, 1e9), num(body, "saved", 0, 0, 1e9),
                       int(num(body, "months", 6, 1, 240)), an["clean"], an["as_of"], extra_monthly=num(body, "extra", 0, 0, 1e8))
    return ok(**plan)


@bp.get("/goals")
@login_required
def goals_list():
    return ok(goals=frame_records(db.load_goals(store().db_path(uid()))))


@bp.post("/goals")
@login_required
@with_data
def goals_add(an):
    body = request.get_json(silent=True) or {}
    name = str(body.get("name", "")).strip()[:60]
    if not name:
        return err("Give the goal a name.")
    months = int(num(body, "months", 6, 1, 240))
    deadline = (an["as_of"] + pd.DateOffset(months=months)).strftime("%Y-%m-%d")
    db.add_goal(name, num(body, "target", 100000, 1, 1e9), num(body, "saved", 0, 0, 1e9), deadline, store().db_path(uid()))
    return ok(added=True)


@bp.delete("/goals/<int:goal_id>")
@login_required
def goals_delete(goal_id: int):
    db.delete_goal(goal_id, store().db_path(uid()))
    return ok(deleted=True)


# ----------------------------------------------------------------------------- assistant
@bp.get("/ask/examples")
@login_required
def ask_examples():
    return ok(examples=EXAMPLES, llm_available=llm_available())


@bp.post("/ask")
@login_required
@with_data
def ask(an):
    body = request.get_json(silent=True) or {}
    q = str(body.get("question", "")).strip()[:300]
    if not q:
        return err("Type a question first.")
    fc = an["fc"] if an["fc"] is not None else pd.DataFrame(columns=["month", "category", "forecast", "lo", "hi"])
    bot = FinanceAssistant(an["df"], an["clean"], an["det"], fc, an["as_of"], db.load_budgets(store().db_path(uid())))
    ans = bot.ask(q)
    text, phrased = ans.text, False
    if body.get("use_llm") and llm_available():
        nicer = llm_rephrase(q, ans)
        if nicer:
            text, phrased = nicer, True
    return ok(text=text, computed=ans.text, phrased_by_ai=phrased, intent=ans.intent, table=frame_table(ans.table))


# ----------------------------------------------------------------------------- model lab
@bp.get("/model")
@login_required
def model_info():
    m = store().model(uid())
    df = db.load_transactions(store().db_path(uid()))
    met = m.metrics or {}
    report = []
    for label, vals in (met.get("report") or {}).items():
        if label in met.get("labels", []):
            report.append({"category": label, **{k: vals[k] for k in ("precision", "recall", "f1-score", "support")}})
    return ok(model_name=m.model_name, comparison=frame_records(m.comparison), memory_size=len(m.memory),
              review_threshold=REVIEW_THRESHOLD,
              holdout={k: met.get(k) for k in ("accuracy", "macro_f1", "auto_accept_coverage", "auto_accept_accuracy",
                                               "review_queue_rate", "ece", "n_test")},
              report=report, labels=met.get("labels", []), confusion=met.get("confusion", []),
              calibration=met.get("calibration", []), stress=m.stress,
              label_counts=df["label_source"].value_counts().to_dict() if len(df) else {})
