"""Synthetic yet realistic transaction history (Pakistani merchants, PKR).

Amounts are negative for expenses and positive for income. The generator
also injects a known set of anomalies (inflated charges, duplicates and a
suspicious big-ticket merchant) so the anomaly detector can be *measured*
rather than just eyeballed.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

# category -> list of (merchant, typical amount in PKR)
MERCHANTS: dict[str, list[tuple[str, float]]] = {
    "Groceries": [("IMTIAZ SUPER MARKET", 4200), ("CARREFOUR", 5200), ("METRO CASH CARRY", 7800),
                  ("AL-FATAH STORE", 3300), ("CHASE UP", 2900), ("GREEN VALLEY MART", 2400),
                  ("FOODPANDA PANDAMART", 2100)],
    "Dining": [("HARDEES", 1500), ("KFC", 1700), ("FOODPANDA", 1400), ("MCDONALDS", 1300),
               ("BURGER LAB", 1900), ("BUNDU KHAN", 2300), ("CAFE AROMA", 1100), ("OPTP", 2600)],
    "Transport": [("CAREEM RIDE", 650), ("INDRIVER", 520), ("UBER TRIP", 780),
                  ("SHELL PETROL PUMP", 4500), ("PSO FUEL", 4200), ("TOTAL PARCO", 3900),
                  ("ORANGE LINE METRO", 80)],
    "Utilities": [("LESCO ELECTRICITY BILL", 9000), ("SNGPL GAS BILL", 2200),
                  ("WASA WATER BILL", 1100)],
    "Mobile & Internet": [("JAZZ LOAD", 800), ("ZONG PACKAGE", 700), ("TELENOR RECHARGE", 600),
                          ("UFONE EASYLOAD", 500), ("PTCL BROADBAND", 3500), ("NAYATEL", 4200)],
    "Shopping": [("DARAZ.PK", 4300), ("KHAADI", 6800), ("OUTFITTERS", 4500), ("SANA SAFINAZ", 9500),
                 ("GUL AHMED", 7200), ("BREAKOUT", 3600), ("STYLO SHOES", 4800)],
    "Entertainment": [("NETFLIX", 1500), ("SPOTIFY", 550), ("CINEPAX", 1800), ("STEAM GAMES", 2600),
                      ("YOUTUBE PREMIUM", 700), ("XBOX GAME PASS", 1600)],
    "Health": [("DVAGO PHARMACY", 1700), ("FAZAL DIN PHARMA", 1300), ("CHUGHTAI LAB", 3200),
               ("SHIFA CLINIC", 2800), ("GYM MEMBERSHIP FEE", 4000)],
    "Education": [("UDEMY COURSE", 3800), ("COURSERA SUBSCRIPTION", 5200), ("URDU BAZAR BOOKS", 2500),
                  ("COACHING ACADEMY", 6000)],
    "Rent & Housing": [("HOSTEL RENT", 28000), ("MAINTENANCE CHARGES", 2500)],
    "Transfers": [("IBFT TO", 5000), ("RAAST TRANSFER TO", 4000), ("EASYPAISA SENT", 2500),
                  ("JAZZCASH SENT", 2000)],
    "Income": [("SALARY CREDIT", 160000), ("FREELANCE PAYMENT", 22000), ("UPWORK WITHDRAWAL", 30000)],
}

# expected number of purchases per month for the variable categories
MONTHLY_RATE = {"Groceries": 6, "Dining": 8, "Transport": 7, "Shopping": 2.0,
                "Entertainment": 1.5, "Health": 1.4, "Education": 0.8, "Transfers": 3}
NAMES = ["ALI RAZA", "SARA KHAN", "HASSAN AHMED", "FATIMA NOOR", "BILAL SHEIKH", "AYESHA MALIK"]
PREFIXES = ["POS PURCHASE", "DEBIT CARD", "ONLINE TXN", "", "", "POS"]
CITY = ["LHR", "LAHORE", "PK", "", ""]


def _describe(rng: np.random.Generator, merchant: str) -> str:
    """Make a messy bank-statement style description out of a merchant name."""
    name = merchant
    if merchant in ("IBFT TO", "RAAST TRANSFER TO"):
        name = f"{merchant} {rng.choice(NAMES)}"
    pre = rng.choice(PREFIXES)
    city = rng.choice(CITY)
    ref = f"REF{rng.integers(1000, 99999999)}" if rng.random() < 0.6 else ""
    text = " ".join(p for p in (pre, name, city, ref) if p)
    style = rng.random()
    if style < 0.12:
        text = text.title()
    elif style < 0.18:
        text = text.lower()
    return text


def _seasonal(cat: str, month: int) -> float:
    if cat == "Shopping":
        return {3: 1.7, 4: 1.7, 6: 1.5, 12: 1.6}.get(month, 1.0)   # Eid / winter sales
    if cat == "Dining":
        return 1.25 if month in (12, 1) else 1.0
    if cat == "Entertainment":
        return 1.3 if month in (6, 7) else 1.0
    return 1.0


def generate_transactions(months: int = 18, end: dt.date | None = None,
                          seed: int = 42, inject_anomalies: bool = True) -> pd.DataFrame:
    """Return a DataFrame[date, description, amount, category, injected_anomaly]."""
    rng = np.random.default_rng(seed)
    end = end or dt.date.today()
    end_ts = pd.Timestamp(end)
    first_month = (end_ts.to_period("M") - (months - 1)).to_timestamp()
    rows: list[dict] = []

    def add(date, merchant, base, cat, sigma=0.35, sign=-1, fixed=False):
        amount = base if fixed else base * float(rng.lognormal(0, sigma))
        rows.append({"date": pd.Timestamp(date), "description": _describe(rng, merchant),
                     "amount": sign * round(amount), "category": cat, "injected_anomaly": False})

    for m in pd.period_range(first_month, end_ts.to_period("M"), freq="M"):
        month, days = m.month, m.days_in_month
        dstart = m.to_timestamp()
        day = lambda d: dstart + pd.Timedelta(days=int(min(d, days)) - 1)  # noqa: E731

        # ---- income ----
        add(day(1), "SALARY CREDIT", 160000, "Income", fixed=True, sign=1)
        for _ in range(rng.poisson(1.1)):
            merch, base = MERCHANTS["Income"][int(rng.integers(1, 3))]
            add(day(rng.integers(3, 27)), merch, base, "Income", sigma=0.4, sign=1)

        # ---- fixed monthly commitments ----
        add(day(2), "HOSTEL RENT", 28000, "Rent & Housing", fixed=True)
        add(day(5), "MAINTENANCE CHARGES", 2500, "Rent & Housing", fixed=True)
        summer = 1.9 if month in (6, 7, 8, 9) else (0.8 if month in (12, 1, 2) else 1.0)
        add(day(12), "LESCO ELECTRICITY BILL", 7000 * summer, "Utilities", sigma=0.08)
        gas = 2.6 if month in (11, 12, 1, 2) else 0.7
        add(day(14), "SNGPL GAS BILL", 1600 * gas, "Utilities", sigma=0.08)
        add(day(16), "WASA WATER BILL", 1100, "Utilities", fixed=True)
        add(day(8), "PTCL BROADBAND", 3500, "Mobile & Internet", fixed=True)
        add(day(15), "NETFLIX", 1500, "Entertainment", fixed=True)
        add(day(20), "SPOTIFY", 550, "Entertainment", fixed=True)
        if month in (2, 9):
            add(day(10), "UNIVERSITY FEE", 65000, "Education", fixed=True)
        for _ in range(rng.integers(1, 4)):
            merch, base = MERCHANTS["Mobile & Internet"][int(rng.integers(0, 4))]
            add(day(rng.integers(1, 29)), merch, base, "Mobile & Internet", sigma=0.3)

        # ---- variable spending ----
        for cat, rate in MONTHLY_RATE.items():
            for _ in range(rng.poisson(rate * _seasonal(cat, month))):
                merch, base = MERCHANTS[cat][int(rng.integers(len(MERCHANTS[cat])))]
                if cat == "Entertainment" and merch in ("NETFLIX", "SPOTIFY"):
                    continue
                add(day(rng.integers(1, days + 1)), merch, base, cat)

    df = pd.DataFrame(rows)
    df = df[df["date"] <= end_ts].reset_index(drop=True)

    # ---- label noise: genuinely ambiguous "MISC PAYMENT" rows (~2.5%) ----
    exp_idx = df.index[df["amount"] < 0].to_numpy()
    for i in rng.choice(exp_idx, size=int(0.025 * len(exp_idx)), replace=False):
        df.loc[i, "description"] = f"MISC PAYMENT REF{rng.integers(1000, 99999)}"

    # ---- inject known anomalies (after a 4-month warm-up) ----
    if inject_anomalies:
        warm = df["date"].min() + pd.DateOffset(months=4)
        cand = df.index[(df["amount"] < 0) & (df["date"] >= warm) &
                        df["category"].isin(["Dining", "Shopping", "Entertainment", "Transport", "Groceries"]) &
                        ~df["description"].str.contains("MISC", case=False)].to_numpy()
        for i in rng.choice(cand, size=12, replace=False):          # inflated charges
            df.loc[i, "amount"] = int(df.loc[i, "amount"] * rng.uniform(6, 11))
            df.loc[i, "injected_anomaly"] = True
        dup_src = rng.choice([c for c in cand if not df.loc[c, "injected_anomaly"]], size=5, replace=False)
        dups = df.loc[dup_src].copy()
        dups["date"] = dups["date"] + pd.Timedelta(days=1)
        dups["injected_anomaly"] = True
        df = pd.concat([df, dups], ignore_index=True)
        late = df["date"].between(warm, end_ts)
        picks = rng.choice(df.index[late & (df["amount"] < 0)].to_numpy(), size=3, replace=False)
        fraud = pd.DataFrame({
            "date": df.loc[picks, "date"].to_numpy(),
            "description": ["ONLINE TXN ALIEXPRESS GLOBAL", "ONLINE TXN GLOBAL GADGETS LTD", "ONLINE TXN CRYPTOPAY INTL"],
            "amount": [-int(rng.integers(48000, 92000)) for _ in range(3)],
            "category": "Shopping", "injected_anomaly": True})
        df = pd.concat([df, fraud], ignore_index=True)

    df = df[df["date"] <= end_ts]
    return df.sort_values("date", kind="stable").reset_index(drop=True)
