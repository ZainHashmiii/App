import numpy as np
import pandas as pd
import pytest

from finance_ai import ingest as G


@pytest.mark.parametrize("text,expected", [("Rs. 1,200.50 DR", -1200.5), ("(450)", -450.0), ("2,000 CR", 2000.0),
                                           ("-75.5", -75.5), ("PKR 3,400", 3400.0), ("-Rs.500", -500.0),
                                           ("1,234,567.89", 1234567.89)])
def test_parse_number(text, expected):
    assert G.parse_number(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", "-", None, np.nan])
def test_parse_number_unreadable(text):
    assert np.isnan(G.parse_number(text))


def test_debit_credit_layout_and_summary_rows():
    raw = pd.DataFrame({"Transaction Date": ["20/10/2026", "21/10/2026", "22/10/2026 14:03:11", "Total"],
                        "Narration": ["POS KFC", "Salary", "CAREEM", "Total"],
                        "Withdrawal": ["1,200", "", "450.5", ""], "Deposit": ["", "160,000", "", ""]})
    clean, rep = G.standardize(raw)
    assert list(clean["amount"]) == [-1200.0, 160000.0, -450.5]
    assert rep.date_format == "%d/%m/%Y" and rep.dropped == 1
    assert clean["date"].dt.day.tolist() == [20, 21, 22]          # day-first, not month-first


def test_single_amount_column_with_dr_cr_suffix():
    raw = pd.DataFrame({"Date": ["2026-10-01"] * 6, "Details": list("abcdef"),
                        "Amount": ["1,000 DR", "2,000 CR", "(300)", "Rs. 50 DR", "75", "10 DR"]})
    clean, _ = G.standardize(raw)
    assert clean["amount"].tolist() == [-1000, 2000, -300, -50, 75, -10]


def test_positive_amounts_warning_and_override():
    raw = pd.DataFrame({"date": ["2026-10-01"] * 8, "description": list("abcdefgh"), "amount": [100] * 8})
    clean, rep = G.standardize(raw)
    assert (clean["amount"] > 0).all() and any("positive" in w for w in rep.warnings)
    clean2, _ = G.standardize(raw, positive_means_expense=True)
    assert (clean2["amount"] < 0).all()


def test_type_column_decides_sign():
    raw = pd.DataFrame({"date": ["2026-10-01", "2026-10-02"], "description": ["a", "b"], "amount": [500, 900],
                        "Type": ["Debit", "Credit"]})
    clean, _ = G.standardize(raw)
    assert clean["amount"].tolist() == [-500, 900]


def test_missing_columns_give_helpful_error():
    with pytest.raises(ValueError, match="Could not find column"):
        G.standardize(pd.DataFrame({"foo": [1], "bar": [2]}))
    with pytest.raises(ValueError, match="empty"):
        G.standardize(pd.DataFrame())


def test_synonym_headers():
    assert G.map_columns(["Value Date", "Transaction Details", "Paid out", "Paid in"]) == {
        "date": "Value Date", "description": "Transaction Details", "debit": "Paid out", "credit": "Paid in"}
