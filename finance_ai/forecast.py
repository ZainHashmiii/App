"""Spending forecasting with automatic model selection.

Six candidate forecasters compete in a rolling-origin backtest (train on months
1..t, predict month t+1, repeat). The winner by weighted MAPE is used for the
real forecast and its backtest residuals provide an 80% prediction interval.

Candidates: naive, 3-month moving average, simple exponential smoothing (per-category
alpha), seasonal blend, pooled Ridge regression and pooled Gradient Boosting (the two
ML models learn across *all* categories using normalised lag + calendar features),
and an ensemble of the three strongest ideas.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

LAGS = 3
Z80 = 1.2816  # normal quantile for an 80% interval


# ------------------------------------------------------------------ data prep
def complete_months(df: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Drop the current, still-running month so forecasts train on complete data only."""
    as_of = pd.Timestamp(as_of or df["date"].max())
    last_period = as_of.to_period("M")
    if as_of.day < last_period.days_in_month:
        return df[df["date"].dt.to_period("M") < last_period]
    return df


def monthly_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Months x categories matrix of expense totals (positive numbers, zero-filled)."""
    exp = df[(df["amount"] < 0)].copy()
    exp["spend"] = -exp["amount"]
    exp["month"] = exp["date"].dt.to_period("M")
    m = exp.groupby(["month", "category"])["spend"].sum().astype(float).unstack(fill_value=0.0)
    full = pd.period_range(m.index.min(), m.index.max(), freq="M")
    return m.reindex(full, fill_value=0.0)


# ------------------------------------------------------------------ forecasters
# each takes (M: T x C ndarray, months: PeriodIndex length T) -> next-month vector (C,)
def f_naive(M, months):
    return M[-1].copy()


def f_ma3(M, months):
    return M[-3:].mean(axis=0)


def f_ses(M, months):
    out = np.zeros(M.shape[1])
    for c in range(M.shape[1]):
        x = M[:, c]
        best = (np.inf, 0.5, x[0])
        for a in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
            level, sse = x[0], 0.0
            for v in x[1:]:
                sse += (v - level) ** 2
                level = a * v + (1 - a) * level
            if sse < best[0]:
                best = (sse, a, level)
        out[c] = best[2]
    return out


def f_seasonal(M, months):
    if len(M) >= 13:                     # blend recent level with the same month last year
        return 0.6 * M[-3:].mean(axis=0) + 0.4 * M[-12]
    return f_ma3(M, months)


def _pooled_xy(M, months):
    T, C = M.shape
    scale = M.mean(axis=0) + 1e-9
    X, y = [], []
    for c in range(C):
        for t in range(LAGS, T):
            mo = months[t].month
            X.append([*(M[t - k, c] / scale[c] for k in range(1, LAGS + 1)),
                      np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)])
            y.append(M[t, c] / scale[c])
    nxt = months[-1] + 1
    Xn = np.array([[*(M[-k, c] / scale[c] for k in range(1, LAGS + 1)),
                    np.sin(2 * np.pi * nxt.month / 12), np.cos(2 * np.pi * nxt.month / 12)]
                   for c in range(C)])
    return np.array(X), np.array(y), Xn, scale


def _pooled(M, months, make):
    if len(M) < LAGS + 4:
        return f_ma3(M, months)
    X, y, Xn, scale = _pooled_xy(M, months)
    return np.clip(make().fit(X, y).predict(Xn), 0, None) * scale


def f_ridge(M, months):
    return _pooled(M, months, lambda: Ridge(alpha=1.0))


def f_gbr(M, months):
    return _pooled(M, months, lambda: GradientBoostingRegressor(
        n_estimators=120, max_depth=2, learning_rate=0.05, subsample=0.9, random_state=0))


def f_ensemble(M, months):
    return np.mean([f_ses(M, months), f_ridge(M, months), f_gbr(M, months)], axis=0)


MODELS = {"Naive (last month)": f_naive, "Moving average (3m)": f_ma3,
          "Exponential smoothing": f_ses, "Seasonal blend": f_seasonal,
          "Ridge (pooled ML)": f_ridge, "Gradient boosting (pooled ML)": f_gbr,
          "Ensemble (SES+Ridge+GBR)": f_ensemble}


# ------------------------------------------------------------------ backtest
def backtest(M: pd.DataFrame, n_origins: int = 6, min_train: int = 8):
    """Rolling-origin evaluation. Returns (leaderboard, residuals{model: (n_origins x C)})."""
    values, months = M.to_numpy(float), M.index
    T = len(values)
    origins = list(range(max(min_train, T - n_origins), T))
    if not origins:
        return pd.DataFrame(), {}
    res = {name: [] for name in MODELS}
    acts = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for t in origins:
            acts.append(values[t])
            for name, f in MODELS.items():
                res[name].append(f(values[:t], months[:t]) - values[t])
    acts = np.array(acts)
    rows = []
    for name, errs in res.items():
        e = np.array(errs)
        rows.append({"Model": name,
                     "wMAPE %": 100 * np.abs(e).sum() / acts.sum(),
                     "MAE / category (PKR)": np.abs(e).mean(),
                     "Total-spend error %": 100 * np.mean(np.abs(e.sum(axis=1)) / acts.sum(axis=1)),
                     "Bias %": 100 * e.sum() / acts.sum()})
    board = pd.DataFrame(rows).sort_values("wMAPE %").reset_index(drop=True)
    return board, {k: np.array(v) for k, v in res.items()}


# ------------------------------------------------------------------ forecast
def forecast(df: pd.DataFrame, horizon: int = 3, as_of=None, n_origins: int = 6):
    """Forecast spending per category for the next `horizon` months.

    Returns (forecast_long_df, leaderboard, best_model_name). The forecast frame has
    month, category, forecast, lo, hi (80% interval)."""
    M = monthly_matrix(complete_months(df, as_of))
    cats = list(M.columns)
    if len(M) < 4:
        raise ValueError("Need at least 4 complete months of history to forecast.")
    board, resid = backtest(M, n_origins=n_origins)
    if board.empty:                        # short history: fall back gracefully
        best = "Moving average (3m)"
        sigma = 0.25 * M.to_numpy()[-3:].mean(axis=0)
    else:
        best = board.loc[0, "Model"]
        r = resid[best]
        sigma = r.std(axis=0, ddof=1) if len(r) > 1 else np.abs(r[0])
        sigma = np.maximum(sigma, 0.05 * M.to_numpy()[-6:].mean(axis=0))
    f = MODELS[best]
    values, months = M.to_numpy(float), M.index
    rows = []
    for h in range(1, horizon + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = np.clip(f(values, months), 0, None)
        width = Z80 * sigma * np.sqrt(h)
        nxt = months[-1] + 1
        for c, cat in enumerate(cats):
            rows.append({"month": nxt, "category": cat, "forecast": pred[c],
                         "lo": max(0.0, pred[c] - width[c]), "hi": pred[c] + width[c]})
        values = np.vstack([values, pred])        # recursive multi-step
        months = months.append(pd.PeriodIndex([nxt]))
    return pd.DataFrame(rows), board, best
