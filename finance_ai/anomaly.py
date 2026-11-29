"""Hybrid anomaly & fraud detection.

Four independent signals are fused into one severity score:
 1. Robust z-score (median/MAD on log-amounts) against the merchant's own history,
    falling back to the category when the merchant is new.
 2. Duplicate charge: same merchant & amount again within `dup_days`.
 3. First-seen merchant with a very large charge.
 4. Unsupervised Isolation Forest, used as supporting evidence only.
Every flag comes with a human-readable reason.
"""
from __future__ import annotations

import heapq

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .categorizer import merchant_key

MAD_FLOOR = 0.20          # log-scale floor so very stable merchants don't over-trigger


def _robust_z(logv: pd.Series, base: pd.Series) -> pd.Series:
    med = logv.groupby(base).transform("median")
    mad = (logv - med).abs().groupby(base).transform("median")
    return 0.6745 * (logv - med) / mad.clip(lower=MAD_FLOOR)


def detect(df: pd.DataFrame, z_thresh: float = 3.0, contamination: float = 0.02,
           dup_days: int = 2, seed: int = 0) -> pd.DataFrame:
    """Return df plus is_anomaly, anomaly_score (0-1), anomaly_level, anomaly_reason."""
    d = df.copy().reset_index(drop=True)
    d["is_anomaly"], d["anomaly_score"], d["anomaly_level"], d["anomaly_reason"] = False, 0.0, "", ""
    ex = d["amount"] < 0
    if ex.sum() < 20:
        return d
    e = d[ex].copy()
    e["spend"] = -e["amount"]
    e["logv"] = np.log1p(e["spend"])
    e["mkey"] = e["description"].map(merchant_key)

    m_count = e.groupby("mkey")["spend"].transform("size")
    c_count = e.groupby("category")["spend"].transform("size")
    base = pd.Series(np.where(m_count >= 3, "m:" + e["mkey"], np.where(c_count >= 8, "c:" + e["category"], "global")),
                     index=e.index)
    e["rz"] = _robust_z(e["logv"], base)
    cat_med = e.groupby("category")["spend"].transform("median")

    reasons: dict[int, list[tuple[float, str]]] = {i: [] for i in e.index}
    for i, r in e.iterrows():
        # Utility bills swing with the seasons (AC in summer, heating in winter) -> stricter threshold.
        thr = z_thresh + 2.0 if r["category"] == "Utilities" else z_thresh
        if r["rz"] >= thr:
            ref = np.expm1(e.loc[base == base[i], "logv"].median())
            reasons[i].append((min(1.0, 0.5 + (r["rz"] - thr) / 6),
                               f"{r['spend'] / max(ref, 1):.1f}x the usual amount for {r['mkey'] if base[i].startswith('m:') else r['category']}"))
    # duplicates (flag the LATER charge only)
    srt = e.sort_values("date")
    for _, g in srt.groupby(["mkey", "spend"]):
        if len(g) > 1:
            gaps = g["date"].diff().dt.days
            for i in g.index[(gaps <= dup_days).to_numpy()]:
                reasons[i].append((0.70, "possible duplicate charge (same merchant & amount within "
                                         f"{dup_days} days)"))
    # unfamiliar merchant, big ticket
    big = (m_count <= 2) & (e["spend"] > 5 * cat_med)
    for i in e.index[big]:
        reasons[i].append((0.65, "first-seen merchant with an unusually large charge"))
    # isolation forest as supporting evidence
    X = np.column_stack([e["rz"].clip(-8, 12), e["logv"], e["date"].dt.day / 31, e["date"].dt.dayofweek / 6])
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(X)
    flagged = iso.predict(X) == -1
    for i in e.index[flagged & (e["rz"].to_numpy() >= 2.5)]:
        reasons[i].append((0.50, "statistical outlier (Isolation Forest)"))

    for i, rs in reasons.items():
        if rs:
            score = min(1.0, max(s for s, _ in rs) + 0.08 * (len(rs) - 1))
            d.loc[i, ["is_anomaly", "anomaly_score"]] = [True, score]
            d.loc[i, "anomaly_level"] = "High" if score >= 0.8 else ("Medium" if score >= 0.6 else "Low")
            d.loc[i, "anomaly_reason"] = "; ".join(sorted({t for _, t in rs}))
    return d


def top_anomalies(detected: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    """Most severe k anomalies via a heap (O(n log k))."""
    idx = [(r.anomaly_score, abs(r.amount), i) for i, r in detected[detected["is_anomaly"]].iterrows()]
    best = heapq.nlargest(k, idx)
    return detected.loc[[i for _, _, i in best]]


def evaluate(detected: pd.DataFrame, truth: pd.Series) -> dict:
    """Precision / recall / F1 against injected ground truth."""
    pred, truth = detected["is_anomaly"].to_numpy(bool), truth.to_numpy(bool)
    tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def clean_history(detected: pd.DataFrame) -> pd.DataFrame:
    """History with flagged transactions removed - use this as the baseline for forecasts and budgets,
    so one-off spikes or fraud do not distort what 'normal' spending looks like."""
    keep = detected[~detected["is_anomaly"]]
    return keep.drop(columns=["is_anomaly", "anomaly_score", "anomaly_level", "anomaly_reason"]).reset_index(drop=True)
