"""Budget advisor, month-end projection, goal planning (Monte Carlo) and financial health score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import NEEDS, WANTS
from .forecast import complete_months
from .insights import monthly_summary


def _avg_by_category(df: pd.DataFrame, as_of, months: int = 6) -> tuple[pd.Series, float]:
    d = complete_months(df, as_of)
    d = d.assign(month=d["date"].dt.to_period("M"))
    recent = sorted(d["month"].unique())[-months:]
    d = d[d["month"].isin(recent)]
    spend = (-d[d["amount"] < 0].groupby("category")["amount"].sum()) / max(len(recent), 1)
    income = d[d["amount"] > 0]["amount"].sum() / max(len(recent), 1)
    return spend, float(income)


def suggest_budgets(df: pd.DataFrame, as_of=None, savings_target: float = 0.20,
                    buffer: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """Need-based budgets: keep essentials (+buffer), trim wants only as much as required."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    avg, income = _avg_by_category(df, as_of)
    avg = avg.drop(labels=["Income"], errors="ignore")
    limits = {}
    for cat, v in avg.items():
        limits[cat] = v * (1 + buffer) if cat in NEEDS else v
    allowed = income * (1 - savings_target)
    fixed = sum(v for c, v in limits.items() if c not in WANTS)
    wants_total = sum(v for c, v in limits.items() if c in WANTS)
    room = allowed - fixed
    factor = 1.0 if room >= wants_total else max(0.35, room / wants_total) if wants_total else 1.0
    for c in list(limits):
        if c in WANTS:
            limits[c] *= factor
    table = pd.DataFrame({
        "category": list(avg.index),
        "group": ["Need" if c in NEEDS else "Want" if c in WANTS else "Other" for c in avg.index],
        "avg_monthly": avg.values,
        "suggested_limit": [limits[c] for c in avg.index]})
    table["change_pct"] = np.where(table["avg_monthly"] > 0,
                                   100 * (table["suggested_limit"] / table["avg_monthly"] - 1), 0.0)
    total = table["suggested_limit"].sum()
    summary = {"income": income, "savings_target": savings_target, "allowed_spend": allowed,
               "total_budget": total, "projected_savings": income - total,
               "projected_savings_rate": (income - total) / income if income else 0.0,
               "wants_trim_pct": (1 - factor) * 100, "feasible": room > 0 and factor >= 0.35}
    return table.sort_values("suggested_limit", ascending=False).reset_index(drop=True), summary


def _cum_share(df: pd.DataFrame, as_of, category: str) -> float:
    """Typical fraction of a category's monthly spend already made by this day of the month."""
    d = complete_months(df, as_of)
    d = d[(d["amount"] < 0) & (d["category"] == category)]
    if d.empty:
        return as_of.day / as_of.days_in_month
    day = as_of.day
    shares = []
    for _, g in d.groupby(d["date"].dt.to_period("M")):
        total = -g["amount"].sum()
        if total > 0:
            shares.append(-g[g["date"].dt.day <= day]["amount"].sum() / total)
    return float(np.mean(shares)) if shares else day / as_of.days_in_month


def month_progress(df: pd.DataFrame, budgets: dict[str, float], as_of=None) -> pd.DataFrame:
    """Spent so far, projected month-end spend (using each category's own spending rhythm) and status."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    cur = as_of.to_period("M")
    now = df[(df["amount"] < 0) & (df["date"].dt.to_period("M") == cur) & (df["date"] <= as_of)]
    spent = -now.groupby("category")["amount"].sum()
    avg, _ = _avg_by_category(df, as_of)
    rows = []
    for cat, limit in budgets.items():
        s = float(spent.get(cat, 0.0))
        share = min(max(_cum_share(df, as_of, cat), 0.0), 1.0)
        projected = s + (1 - share) * float(avg.get(cat, 0.0))
        status = "Over budget" if s > limit else "At risk" if projected > limit else "On track"
        rows.append({"category": cat, "limit": limit, "spent": s, "projected": projected,
                     "used_pct": 100 * s / limit if limit else 0.0, "status": status})
    return pd.DataFrame(rows).sort_values("used_pct", ascending=False).reset_index(drop=True)


def goal_plan(target: float, saved: float, months_left: int, df: pd.DataFrame, as_of=None,
              n_sims: int = 5000, seed: int = 0, extra_monthly: float = 0.0) -> dict:
    """Probability of hitting a savings goal, by bootstrapping the user's own monthly surplus."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    ms = monthly_summary(complete_months(df, as_of))
    hist = ms["net"].tail(12).to_numpy()
    months_left = max(int(months_left), 1)
    need = max(target - saved, 0.0)
    required = need / months_left
    if need == 0:
        return {"required_monthly": 0.0, "avg_surplus": float(hist.mean()), "probability": 1.0,
                "shortfall_per_month": 0.0, "expected_final": saved}
    rng = np.random.default_rng(seed)
    sims = rng.choice(hist, size=(n_sims, months_left), replace=True).sum(axis=1) + extra_monthly * months_left + saved
    return {"required_monthly": required, "avg_surplus": float(hist.mean()),
            "probability": float((sims >= target).mean()),
            "shortfall_per_month": max(required - float(hist.mean()) - extra_monthly, 0.0),
            "expected_final": float(sims.mean())}


def health_score(df: pd.DataFrame, as_of=None, anomalies: pd.DataFrame | None = None) -> dict:
    """0-100 score: savings rate (40) + stability (20) + discretionary share (20) + clean account (20)."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    d = complete_months(df, as_of)
    ms = monthly_summary(d).tail(6)
    if ms.empty:
        return {"score": 0, "components": {}}
    rate = ms["net"].sum() / max(ms["income"].sum(), 1)
    sav = 40 * float(np.clip(rate / 0.20, 0, 1))
    cv = ms["expense"].std(ddof=0) / max(ms["expense"].mean(), 1)
    stab = 20 * float(1 - np.clip(cv / 0.5, 0, 1))
    wants = d[(d["amount"] < 0) & d["category"].isin(WANTS)]
    w_ratio = (-wants["amount"].sum() / max(len(ms), 1)) / max(ms["income"].mean(), 1)
    disc = 20 * float(1 - np.clip((w_ratio - 0.15) / 0.25, 0, 1))
    clean = 20.0
    if anomalies is not None:
        recent = anomalies[anomalies["is_anomaly"] & (anomalies["date"] >= as_of - pd.Timedelta(days=90))]
        clean = max(0.0, 20.0 - 4.0 * len(recent[recent["anomaly_level"].isin(["High", "Medium"])]))
    comps = {"Savings rate": (sav, 40), "Spending stability": (stab, 20),
             "Discretionary share": (disc, 20), "Account hygiene": (clean, 20)}
    score = round(sav + stab + disc + clean)
    return {"score": int(score), "savings_rate": float(rate), "components": comps,
            "grade": "Excellent" if score >= 80 else "Good" if score >= 65 else "Fair" if score >= 45 else "Needs attention"}


def what_if(df: pd.DataFrame, as_of=None, cuts: dict[str, float] | None = None, income_change_pct: float = 0.0,
            goal_target: float | None = None, goal_saved: float = 0.0) -> dict:
    """'What happens if I cut dining by 30%?'  Uses 6-month average behaviour from anomaly-cleaned history.

    cuts: {category: percent reduction (negative = increase)}.  Returns before/after savings and goal timing."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    avg, income = _avg_by_category(df, as_of)
    avg = avg.drop(labels=["Income"], errors="ignore")
    cuts = {k: v for k, v in (cuts or {}).items() if v}
    after = {c: v * (1 - cuts.get(c, 0.0) / 100.0) for c, v in avg.items()}
    new_income = income * (1 + income_change_pct / 100.0)
    base_save, new_save = income - float(avg.sum()), new_income - sum(after.values())
    out = {"income": income, "new_income": new_income, "base_spend": float(avg.sum()), "new_spend": sum(after.values()),
           "base_savings": base_save, "new_savings": new_save, "monthly_gain": new_save - base_save,
           "annual_gain": 12 * (new_save - base_save),
           "base_rate": base_save / income if income else 0.0, "new_rate": new_save / new_income if new_income else 0.0,
           "by_category": pd.DataFrame({"category": list(avg.index), "before": avg.values,
                                        "after": [after[c] for c in avg.index]})}
    if goal_target is not None:
        remaining = max(goal_target - goal_saved, 0.0)
        out["goal_months_before"] = remaining / base_save if base_save > 0 else None
        out["goal_months_after"] = remaining / new_save if new_save > 0 else None
    return out
