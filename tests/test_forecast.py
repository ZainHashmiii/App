import numpy as np
import pandas as pd
import pytest

from finance_ai import forecast as F
from conftest import AS_OF


def test_current_partial_month_is_dropped(tx):
    d = F.complete_months(tx, AS_OF)
    assert d["date"].max() < pd.Timestamp("2026-10-01")


def test_monthly_matrix_has_no_gaps(tx):
    M = F.monthly_matrix(F.complete_months(tx, AS_OF))
    assert len(M) == (M.index[-1] - M.index[0]).n + 1 and (M.values >= 0).all()


def test_constant_series_forecast_is_constant():
    months = pd.period_range("2025-01", periods=12, freq="M")
    M = np.full((12, 2), 1000.0)
    for name in ("Naive (last month)", "Moving average (3m)", "Exponential smoothing"):
        assert np.allclose(F.MODELS[name](M, months), 1000.0)


def test_forecast_output_contract(tx):
    fc, board, best = F.forecast(tx, horizon=3, as_of=AS_OF)
    assert fc["month"].nunique() == 3 and best in F.MODELS
    assert (fc["forecast"] >= 0).all() and (fc["lo"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["hi"]).all()
    assert board["wMAPE %"].is_monotonic_increasing
    # intervals should widen with the horizon
    w = fc.assign(w=fc.hi - fc.lo).groupby("month")["w"].sum()
    assert w.iloc[-1] > w.iloc[0]


def test_best_model_beats_naive(tx):
    _, board, _ = F.forecast(tx, as_of=AS_OF)
    naive = board.loc[board.Model == "Naive (last month)", "wMAPE %"].iloc[0]
    assert board.loc[0, "wMAPE %"] <= naive


def test_too_little_history_raises(tx):
    with pytest.raises(ValueError):
        F.forecast(tx[tx.date < "2025-07-01"], as_of="2025-06-30")
