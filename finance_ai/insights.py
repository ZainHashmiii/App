"""Descriptive analytics: summaries, top merchants, subscriptions and plain-English insights."""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

from .categorizer import merchant_key
from .config import CURRENCY, WANTS


def money(x: float) -> str:
    return f"{CURRENCY} {x:,.0f}"


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(month=df["date"].dt.to_period("M"))
    income = d[d["amount"] > 0].groupby("month")["amount"].sum()
    expense = -d[d["amount"] < 0].groupby("month")["amount"].sum()
    out = pd.DataFrame({"income": income, "expense": expense}).fillna(0.0)
    out["net"] = out["income"] - out["expense"]
    out["savings_rate"] = np.where(out["income"] > 0, out["net"] / out["income"], 0.0)
    return out


def top_merchants(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Top-k merchants by total spend using a hash map + heap (O(n + m log k))."""
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for desc, amt in zip(df["description"], df["amount"]):
        if amt < 0:
            key = merchant_key(desc)
            totals[key] += -amt
            counts[key] += 1
    best = heapq.nlargest(k, totals.items(), key=lambda kv: kv[1])
    return pd.DataFrame([{"merchant": m.title(), "total": t, "transactions": counts[m]} for m, t in best])


def detect_recurring(df: pd.DataFrame, min_months: int = 4, max_cv: float = 0.12) -> pd.DataFrame:
    """Find subscriptions / standing payments: same merchant, ~same amount, roughly monthly."""
    e = df[df["amount"] < 0].copy()
    e["spend"] = -e["amount"]
    e["mkey"] = e["description"].map(merchant_key)
    e["month"] = e["date"].dt.to_period("M")
    rows = []
    for key, g in e.groupby("mkey"):
        months = g["month"].nunique()
        if months < min_months or len(g) > 1.25 * months:
            continue
        gaps = g["date"].sort_values().diff().dt.days.dropna()
        if gaps.empty or not (25 <= gaps.median() <= 35) or gaps.between(20, 45).mean() < 0.75:
            continue                                   # not a (roughly) monthly rhythm
        cv = g["spend"].std(ddof=0) / g["spend"].mean()
        if cv <= max_cv:
            gap = gaps.median()
            rows.append({"merchant": key.title(), "category": g["category"].mode().iat[0],
                         "avg_amount": g["spend"].mean(), "months_seen": months,
                         "annual_cost": g["spend"].mean() * 12,
                         "next_expected": g["date"].max() + pd.Timedelta(days=float(gap) if gap == gap else 30)})
    return pd.DataFrame(rows).sort_values("annual_cost", ascending=False).reset_index(drop=True) \
        if rows else pd.DataFrame(columns=["merchant", "category", "avg_amount", "months_seen",
                                           "annual_cost", "next_expected"])


def generate_insights(df: pd.DataFrame, as_of=None, savings_target: float = 0.20,
                      anomalies: pd.DataFrame | None = None, forecast_total: float | None = None) -> list[str]:
    """Rule-based, plain-English observations a user can act on."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    cur = as_of.to_period("M")
    ms = monthly_summary(df)
    past = ms[ms.index < cur].tail(6)
    notes: list[str] = []

    if len(past):
        rate = past["net"].sum() / max(past["income"].sum(), 1)
        tag = "on target" if rate >= savings_target else f"below your {savings_target:.0%} target"
        notes.append(f"Over the last {len(past)} complete months you saved **{rate:.0%}** of income ({tag}).")

    exp = df[df["amount"] < 0].assign(month=lambda x: x["date"].dt.to_period("M"), spend=lambda x: -x["amount"])
    by = exp.groupby(["month", "category"])["spend"].sum().unstack(fill_value=0.0)
    prev = by[by.index < cur]
    if len(prev) >= 4:
        last, base = prev.iloc[-1], prev.iloc[-4:-1].mean()
        delta = (last - base)
        steady = (prev.tail(6) > 0).mean() >= 0.8            # ignore lumpy categories (e.g. semester fees)
        delta = delta[steady[steady].index]
        cat = delta.abs().idxmax()
        if abs(delta[cat]) > 2000 and base[cat] > 0:
            word = "up" if delta[cat] > 0 else "down"
            notes.append(f"**{cat}** was {word} {abs(delta[cat] / base[cat]):.0%} last month versus the prior 3-month "
                         f"average ({money(abs(delta[cat]))} {'more' if delta[cat] > 0 else 'less'}).")
        wants = prev.iloc[-3:][[c for c in prev.columns if c in WANTS]].sum(axis=1).mean()
        inc = past["income"].mean() if len(past) else 0
        if inc and wants / inc > 0.20:
            notes.append(f"Discretionary spending (dining, shopping, entertainment) is **{wants / inc:.0%}** of income - "
                         "the easiest place to free up savings.")

    rec = detect_recurring(df)
    if len(rec):
        notes.append(f"Found **{len(rec)} recurring payments** costing about **{money(rec['annual_cost'].sum())} per year** "
                     "(largest: " + ", ".join(rec['merchant'].head(3)) + ").")
    if anomalies is not None and len(anomalies):
        recent = anomalies[anomalies["is_anomaly"] & (anomalies["date"] >= as_of - pd.Timedelta(days=90))]
        if len(recent):
            hi = int((recent["anomaly_level"] == "High").sum())
            notes.append(f"**{len(recent)} unusual transactions** in the last 90 days ({hi} high severity) - worth a look.")
    if forecast_total is not None and len(past):
        diff = forecast_total - past["expense"].iloc[-1]
        notes.append(f"Next month's spending is forecast at **{money(forecast_total)}**, "
                     f"{'above' if diff > 0 else 'below'} last month by {money(abs(diff))}.")
    return notes
