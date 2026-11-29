import numpy as np
import pandas as pd
import pytest

from finance_ai import anomaly as A
from finance_ai import budget as B
from finance_ai import insights as I
from conftest import AS_OF


def test_anomaly_detection_quality(raw):
    det = A.detect(raw.drop(columns=["injected_anomaly"]))
    r = A.evaluate(det, raw["injected_anomaly"])
    assert r["recall"] >= 0.70 and r["precision"] >= 0.80


def test_every_flag_has_a_reason(tx):
    det = A.detect(tx)
    assert (det.loc[det.is_anomaly, "anomaly_reason"].str.len() > 0).all()
    assert det.loc[~det.is_anomaly, "anomaly_score"].eq(0).all()


def test_duplicate_charge_is_caught(tx):
    row = tx[tx.amount < 0].iloc[100].copy()
    dup = row.copy()
    dup["date"] = row["date"] + pd.Timedelta(days=1)
    det = A.detect(pd.concat([tx, dup.to_frame().T]).assign(
        date=lambda d: pd.to_datetime(d["date"]), amount=lambda d: d["amount"].astype(float)))
    assert det.loc[det.anomaly_reason.str.contains("duplicate"), "amount"].eq(row["amount"]).any()


def test_clean_history_removes_flags(tx):
    det = A.detect(tx)
    clean = A.clean_history(det)
    assert len(clean) == len(tx) - int(det.is_anomaly.sum()) and "is_anomaly" not in clean


def test_top_anomalies_sorted(tx):
    top = A.top_anomalies(A.detect(tx), 5)
    assert len(top) <= 5 and top["anomaly_score"].is_monotonic_decreasing


def test_budget_respects_target_and_protects_needs(tx):
    det = A.detect(tx)
    table, s = B.suggest_budgets(A.clean_history(det), AS_OF, savings_target=0.10)
    needs = table[table.group == "Need"]
    assert (needs.suggested_limit >= needs.avg_monthly - 1e-6).all()
    assert s["projected_savings_rate"] >= 0.10 - 0.01
    harsher, s2 = B.suggest_budgets(A.clean_history(det), AS_OF, savings_target=0.30)
    assert s2["total_budget"] <= s["total_budget"]


def test_goal_probability_monotonic(tx):
    lo = B.goal_plan(400000, 0, 6, tx, AS_OF)["probability"]
    hi = B.goal_plan(400000, 300000, 6, tx, AS_OF)["probability"]
    done = B.goal_plan(100000, 150000, 6, tx, AS_OF)["probability"]
    assert lo <= hi <= done == 1.0


def test_month_progress_statuses(tx):
    prog = B.month_progress(tx, {"Dining": 1.0, "Groceries": 1e9}, AS_OF)
    st = dict(zip(prog.category, prog.status))
    assert st["Dining"] == "Over budget" and st["Groceries"] == "On track"


def test_health_score_bounds(tx):
    hs = B.health_score(tx, AS_OF, A.detect(tx))
    assert 0 <= hs["score"] <= 100 and sum(v for v, _ in hs["components"].values()) - hs["score"] < 1


def test_recurring_and_top_merchants(tx):
    rec = I.detect_recurring(A.clean_history(A.detect(tx)))      # spikes removed first
    assert "Netflix" in set(rec.merchant) and "University Fee" not in set(rec.merchant)
    tm = I.top_merchants(tx, 3)
    assert len(tm) == 3 and tm["total"].is_monotonic_decreasing


def test_what_if_cutting_spend_raises_savings(tx):
    clean = A.clean_history(A.detect(tx))
    base = B.what_if(clean, AS_OF)
    assert base["monthly_gain"] == pytest.approx(0.0, abs=1e-6)
    cut = B.what_if(clean, AS_OF, {"Dining": 50, "Shopping": 50}, goal_target=300000)
    assert cut["monthly_gain"] > 0 and cut["new_rate"] > cut["base_rate"]
    assert cut["annual_gain"] == pytest.approx(12 * cut["monthly_gain"])
    assert cut["goal_months_after"] < cut["goal_months_before"]
    more_income = B.what_if(clean, AS_OF, income_change_pct=10)
    assert more_income["new_savings"] - base["base_savings"] == pytest.approx(0.1 * base["income"])
    worse = B.what_if(clean, AS_OF, {"Dining": -50})
    assert worse["monthly_gain"] < 0
