"""Flexible bank-statement ingestion.

Real statements differ wildly between banks: column names, separate Debit/Credit columns,
"Rs. 1,200 DR" amounts, (1,200) negatives, dd/mm/yyyy dates and summary rows. This module
normalises all of that into the app's standard schema (date, description, amount) and tells
the user exactly what it understood and what it dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SYNONYMS = {
    "date": ["date", "txn date", "transaction date", "posting date", "value date", "booking date",
             "trans date", "tran date", "post date"],
    "description": ["description", "details", "narration", "narrative", "particulars", "memo",
                    "transaction details", "remarks", "transaction description", "merchant", "payee"],
    "amount": ["amount", "amt", "transaction amount", "net amount"],
    "debit": ["debit", "withdrawal", "withdrawals", "dr", "paid out", "debit amount", "money out"],
    "credit": ["credit", "deposit", "deposits", "cr", "paid in", "credit amount", "money in"],
    "type": ["type", "dr cr", "transaction type", "cr dr", "debit credit"],
}
SUMMARY_ROW = re.compile(r"^\s*(opening|closing|total|balance|brought forward|carried forward)\b", re.I)
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d %b %Y", "%d/%m/%y", "%d-%m-%y",
                "%d.%m.%Y", "%b %d, %Y", "%Y/%m/%d", "%m/%d/%Y"]      # day-first wins ties (Pakistan)


@dataclass
class IngestReport:
    mapping: dict = field(default_factory=dict)
    rows_read: int = 0
    rows_kept: int = 0
    date_format: str = ""
    dropped_reasons: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    @property
    def dropped(self) -> int:
        return self.rows_read - self.rows_kept


def _norm(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(h).lower()).strip()


def map_columns(columns) -> dict[str, str]:
    """Find which source column plays which role (exact synonym match first, then 'contains')."""
    norm = {c: _norm(c) for c in columns}
    found: dict[str, str] = {}
    for role, names in SYNONYMS.items():
        for c, n in norm.items():
            if c not in found.values() and n in names:
                found[role] = c
                break
    for role, names in SYNONYMS.items():
        if role in found:
            continue
        for c, n in norm.items():
            if c in found.values() or role == "type":
                continue
            if any(re.search(rf"\b{re.escape(nm)}\b", n) for nm in names if len(nm) > 2):
                found[role] = c
                break
    return found


def parse_number(x) -> float:
    """'Rs. 1,200.50 DR' -> -1200.5   '(450)' -> -450   '2,000 CR' -> 2000   '' -> nan"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip()
    if not s or s in {"-", "--", "nan", "None"}:
        return np.nan
    sign = 1.0
    if s.startswith("(") and s.endswith(")"):
        sign, s = -1.0, s[1:-1]
    up = s.upper()
    m = re.search(r"(CR|DR)\.?\s*$", up)
    if m:
        sign *= -1.0 if m.group(1) == "DR" else 1.0
        s = s[: m.start()]
    if s.strip().startswith("-"):
        sign *= -1.0
    s = re.sub(r"(?i)(rs|pkr|usd|inr|eur|gbp)\.?", " ", s)
    m = re.search(r"\d[\d,]*(?:\.\d+)?|\.\d+", s)       # first number, ignoring 'Rs.', 'PKR', '$'
    if not m:
        return np.nan
    return sign * float(m.group(0).replace(",", ""))


def parse_dates(series: pd.Series) -> tuple[pd.Series, str]:
    s = series.astype(str).str.strip()
    s = s.str.replace(r"[T\s]\d{1,2}:\d{2}(:\d{2})?.*$", "", regex=True)
    best_score, best_fmt, best = -1.0, "", None
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        score = parsed.notna().mean()
        if score > best_score + 1e-9:
            best_score, best_fmt, best = score, fmt, parsed
        if score == 1.0:
            break
    if best_score < 0.6:
        best = pd.to_datetime(s, errors="coerce", dayfirst=True)
        best_fmt = "auto (day-first)"
    return best, best_fmt


def standardize(raw: pd.DataFrame, positive_means_expense: bool = False) -> tuple[pd.DataFrame, IngestReport]:
    """Return (clean DataFrame[date, description, amount], report). Raises ValueError with advice."""
    rep = IngestReport(rows_read=len(raw))
    if raw is None or raw.empty:
        raise ValueError("The file is empty.")
    cols = map_columns(raw.columns)
    rep.mapping = cols
    missing = [r for r in ("date", "description") if r not in cols]
    has_amount = "amount" in cols or ("debit" in cols or "credit" in cols)
    if missing or not has_amount:
        need = missing + ([] if has_amount else ["amount (or debit/credit)"])
        raise ValueError("Could not find column(s): " + ", ".join(need) +
                         f". Columns in your file: {', '.join(map(str, raw.columns))}. "
                         "Rename them or use the sample file as a template.")

    out = pd.DataFrame({"description": raw[cols["description"]].astype(str).str.strip()})
    out["date"], rep.date_format = parse_dates(raw[cols["date"]])

    if "debit" in cols or "credit" in cols:
        debit = raw[cols["debit"]].map(parse_number).abs() if "debit" in cols else 0.0
        credit = raw[cols["credit"]].map(parse_number).abs() if "credit" in cols else 0.0
        out["amount"] = pd.Series(credit).fillna(0) - pd.Series(debit).fillna(0) if "debit" in cols and "credit" in cols \
            else (credit if "credit" in cols else -debit)
        if "amount" in cols:
            rep.warnings.append("Both an amount column and debit/credit columns were found; debit/credit were used.")
    else:
        out["amount"] = raw[cols["amount"]].map(parse_number)
        if "type" in cols and (out["amount"].dropna() >= 0).all():
            t = raw[cols["type"]].astype(str).str.lower()
            neg = t.str.contains(r"debit|\bdr\b|withdraw|expense|out", regex=True)
            out.loc[neg, "amount"] = -out.loc[neg, "amount"].abs()
            rep.warnings.append("Applied the transaction-type column to decide which amounts are expenses.")
        elif positive_means_expense:
            out["amount"] = -out["amount"].abs()
            rep.warnings.append("All amounts were treated as expenses (money out), as you requested.")
        elif (out["amount"].dropna() > 0).all() and len(out) > 5:
            rep.warnings.append("Every amount is positive, so everything will count as income. If this export only "
                                "lists spending, tick 'amounts are expenses' and import again.")

    reasons = {}
    bad_date = out["date"].isna()
    bad_desc = out["description"].eq("") | out["description"].str.lower().isin({"nan", "none"})
    bad_amt = out["amount"].isna()
    summary = out["description"].str.match(SUMMARY_ROW)
    zero = out["amount"].fillna(1).eq(0)
    for name, mask in [("unreadable date", bad_date), ("empty description", bad_desc), ("unreadable amount", bad_amt),
                       ("summary row (opening/closing/total)", summary), ("zero amount", zero)]:
        if mask.sum():
            reasons[name] = int(mask.sum())
    keep = ~(bad_date | bad_desc | bad_amt | summary | zero)
    rep.dropped_reasons = reasons
    clean = out[keep][["date", "description", "amount"]].reset_index(drop=True)
    rep.rows_kept = len(clean)
    if clean.empty:
        raise ValueError("No valid rows found. Check the date and amount formats. " +
                         (f"Dropped: {reasons}" if reasons else ""))
    if rep.date_format == "%m/%d/%Y":
        rep.warnings.append("Dates were read as month/day/year because day/month/year did not fit.")
    return clean, rep
