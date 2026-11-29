"""'Ask your finances' - a grounded question-answering assistant.

How it works (and why it cannot hallucinate numbers)
-----------------------------------------------------
1. Intent + entity extraction: rule-based NLU finds WHAT is asked (spend, compare, why, forecast...),
   WHEN (last month, September, last 3 months...), and WHICH category or merchant.
2. The answer is COMPUTED from the user's transactions and the app's AI engines (forecast, anomalies,
   budgets). Every number in a reply comes from code, not from a language model.
3. Optional: if an ANTHROPIC_API_KEY is set, a language model may rephrase the computed answer in friendlier
   words. It is told to use ONLY the supplied facts, and only that one answer's facts are sent - never the
   statement. If the call fails, the computed answer is shown unchanged.
"""
from __future__ import annotations

import calendar
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import budget as B
from .categorizer import clean as clean_text
from .categorizer import merchant_key
from .config import CATEGORIES
from .insights import detect_recurring, money

CAT_SYNONYMS = {
    "Groceries": ["grocery", "groceries", "supermarket", "kirana"],
    "Dining": ["dining", "food", "eating out", "restaurant", "restaurants", "takeaway", "fast food", "coffee"],
    "Transport": ["transport", "fuel", "petrol", "rides", "commute", "travel"],
    "Utilities": ["utilities", "utility", "bills", "electricity", "water bill", "gas bill"],
    "Mobile & Internet": ["mobile", "internet", "phone", "recharge", "broadband", "wifi"],
    "Shopping": ["shopping", "clothes", "clothing", "fashion"],
    "Entertainment": ["entertainment", "movies", "movie", "gaming", "streaming", "fun"],
    "Health": ["health", "medical", "pharmacy", "doctor", "medicine", "gym"],
    "Education": ["education", "tuition", "courses", "books", "university fee"],
    "Rent & Housing": ["rent", "housing", "hostel", "maintenance"],
    "Transfers": ["transfer", "transfers", "sent money", "raast", "ibft"],
    "Income": ["income", "salary", "earned", "earnings", "freelance"],
}
MONTHS = {n.lower(): i for i, n in enumerate(calendar.month_name) if n}
MONTHS.update({"jan": 1, "feb": 2, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10,
               "nov": 11, "dec": 12})
EXAMPLES = ["How much did I spend on dining last month?", "Why did my spending change last month?",
            "What are my biggest expenses this month?", "Compare this month with last month",
            "What will I spend next month?", "Any suspicious transactions?", "What subscriptions do I pay for?",
            "How much did I save over the last 6 months?", "Am I on track with my budget?",
            "Where does most of my money go?", "How much did I spend at Foodpanda in September?"]


@dataclass
class Answer:
    text: str
    table: pd.DataFrame | None = None
    intent: str = "unknown"
    facts: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- NLU
def detect_intent(q: str) -> str:
    q = q.lower()
    rules = [
        ("subscriptions", r"subscription|recurring|standing order|auto.?pay|monthly payments?"),
        ("anomalies", r"unusual|suspicious|anomal|fraud|strange|duplicate|weird|odd (charge|transaction)"),
        ("forecast", r"forecast|predict|next month|will i spend|expect to spend|projected|going to spend"),
        ("budget", r"budget|over ?spend|on track|within my limit"),
        ("why", r"\bwhy\b|what changed|reason for|explain"),
        ("compare", r"compare|versus|\bvs\b|than last|difference between"),
        ("health", r"health score|financial health|how am i doing"),
        ("savings", r"\bsav(e|ed|ing|ings)\b|how much (can|could) i save"),
        ("categories", r"categor|breakdown|where (does|did) (most of )?my money go|spend the most on|spend most on|most on"),
        ("merchants", r"(top|biggest|most|favou?rite).{0,20}(merchant|store|shop|place|vendor)|where do i (shop|spend) (the )?most"),
        ("biggest", r"(biggest|largest|highest|top|most expensive).{0,20}(expense|purchase|transaction|payment|spend|charge)"),
        ("count", r"how many (transactions|times|purchases|payments)"),
        ("income", r"\bincome\b|how much (did i|do i) (earn|make|get paid)|salary|earned"),
        ("spend", r"how much|spent|spend|cost|total"),
    ]
    for name, pat in rules:
        if re.search(pat, q):
            return name
    return "help"


def parse_period(q: str, as_of: pd.Timestamp):
    """Return (start, end, label) or None. `end` is inclusive."""
    q = q.lower()
    as_of = pd.Timestamp(as_of).normalize()
    cur = as_of.to_period("M")

    def month_span(p: pd.Period):
        return p.to_timestamp(), min(p.to_timestamp(how="end").normalize(), as_of), p.strftime("%B %Y")

    if re.search(r"\bthis month\b|\bso far\b|\bcurrent month\b", q):
        s, e, _ = month_span(cur)
        return s, e, f"so far this month ({cur.strftime('%B')})"
    if re.search(r"\blast month\b|\bprevious month\b", q):
        return month_span(cur - 1)
    m = re.search(r"(?:last|past)\s+(\d+)\s+months?", q)
    if m:
        n = int(m.group(1))
        return (cur - n).to_timestamp(), (cur - 1).to_timestamp(how="end").normalize(), f"the last {n} months"
    m = re.search(r"(?:last|past)\s+(\d+)\s+days?", q)
    if m:
        n = int(m.group(1))
        return as_of - pd.Timedelta(days=n - 1), as_of, f"the last {n} days"
    if re.search(r"\blast week\b|\bpast week\b", q):
        return as_of - pd.Timedelta(days=6), as_of, "the last 7 days"
    if re.search(r"\byesterday\b", q):
        d = as_of - pd.Timedelta(days=1)
        return d, d, "yesterday"
    if re.search(r"\btoday\b", q):
        return as_of, as_of, "today"
    if re.search(r"\bthis year\b", q):
        return pd.Timestamp(year=as_of.year, month=1, day=1), as_of, str(as_of.year)
    if re.search(r"\blast year\b", q):
        y = as_of.year - 1
        return pd.Timestamp(year=y, month=1, day=1), pd.Timestamp(year=y, month=12, day=31), str(y)
    if re.search(r"\ball time\b|\boverall\b|\bever\b|\bin total\b", q):
        return None
    yr = re.search(r"\b(20\d{2})\b", q)
    for word, num in MONTHS.items():
        pat = rf"\b{word}\b"
        if word == "may":
            pat = r"\b(in|during|for|of)\s+may\b"
        if re.search(pat, q):
            year = int(yr.group(1)) if yr else (as_of.year if num <= as_of.month else as_of.year - 1)
            return month_span(pd.Period(year=year, month=num, freq="M"))
    if yr:
        y = int(yr.group(1))
        return pd.Timestamp(year=y, month=1, day=1), min(pd.Timestamp(year=y, month=12, day=31), as_of), str(y)
    return None


def find_category(q: str) -> str | None:
    q = q.lower()
    for cat in CATEGORIES:
        if re.search(rf"\b{re.escape(cat.lower())}\b", q):
            return cat
    best = None
    for cat, words in CAT_SYNONYMS.items():
        for w in words:
            if re.search(rf"\b{re.escape(w)}\b", q) and (best is None or len(w) > best[0]):
                best = (len(w), cat)
    return best[1] if best else None


# ------------------------------------------------------------------------- assistant
class FinanceAssistant:
    def __init__(self, df, clean, detected, forecast_df, as_of, budgets=None):
        self.df, self.clean, self.det, self.fc = df, clean, detected, forecast_df
        self.as_of = pd.Timestamp(as_of).normalize()
        self.budgets = budgets or {}
        self.mkeys = df["description"].map(merchant_key)
        self.merchants = sorted(set(self.mkeys), key=len, reverse=True)

    # ---- helpers
    def _slice(self, period, frame=None):
        d = self.df if frame is None else frame
        if period is None:
            return d
        s, e, _ = period
        return d[(d["date"] >= s) & (d["date"] <= e + pd.Timedelta(hours=23, minutes=59))]

    def _find_merchant(self, q: str) -> str | None:
        qc = " " + clean_text(q) + " "
        for k in self.merchants:
            if k != "unknown" and f" {k} " in qc:
                return k
        words = [w for w in qc.split() if len(w) >= 5]
        firsts = {}
        for k in self.merchants:
            firsts.setdefault(k.split()[0], []).append(k)
        for w in words:
            ks = firsts.get(w)
            if ks and len(set(ks)) == 1 and w not in {"transfer", "payment", "market", "bill"}:
                return ks[0]
        return None

    def _previous(self, period):
        s, e, label = period
        if s.day == 1 and s.to_period("M") == e.to_period("M"):
            ps = (s.to_period("M") - 1).to_timestamp()
            pe = min(ps + (e - s), (s.to_period("M") - 1).to_timestamp(how="end").normalize())
        else:
            span = e - s
            pe, ps = s - pd.Timedelta(days=1), s - pd.Timedelta(days=1) - span
            return ps, pe, f"{ps:%d %b}-{pe:%d %b %Y}"
        full = pe == ps.to_period("M").to_timestamp(how="end").normalize()
        return ps, pe, ps.strftime("%B %Y") if full else f"{ps.strftime('%B %Y')} (days 1-{pe.day})"

    @staticmethod
    def _spend_by_cat(d: pd.DataFrame) -> pd.Series:
        return -d[d["amount"] < 0].groupby("category")["amount"].sum()

    def _default_month(self):
        cur = self.as_of.to_period("M")
        s = cur.to_timestamp()
        return s, self.as_of, f"so far this month ({cur.strftime('%B')})"

    # ---- entry point
    def ask(self, question: str) -> Answer:
        q = question.strip()
        if not q:
            return self._help()
        intent = detect_intent(q)
        period = parse_period(q, self.as_of)
        cat, merchant = find_category(q), self._find_merchant(q)
        handler = getattr(self, f"_h_{intent}", self._help_h)
        ans = handler(q, period, cat, merchant)
        ans.intent = intent
        return ans

    def _help(self) -> Answer:
        return Answer("Ask me about your money, for example:\n\n" + "\n".join(f"- {e}" for e in EXAMPLES), intent="help")

    def _help_h(self, q, period, cat, merchant) -> Answer:
        a = self._help()
        a.text = "I did not quite understand that. " + a.text
        return a

    # ---- handlers
    def _h_spend(self, q, period, cat, merchant) -> Answer:
        if cat == "Income":
            return self._h_income(q, period, cat, merchant)
        period = period or self._default_month()
        d = self._slice(period)
        exp = d[d["amount"] < 0]
        what = "in total"
        if cat:
            exp, what = exp[exp["category"] == cat], f"on **{cat}**"
        if merchant:
            exp = exp[self.mkeys.loc[exp.index] == merchant]
            what = f"at **{merchant.title()}**"
        total = -exp["amount"].sum()
        text = f"You spent **{money(total)}** {what} {self._when(period)} across {len(exp)} transaction(s)."
        if period is not None and len(exp):
            ps, pe, plabel = self._previous(period)
            prev = self.df[(self.df["date"] >= ps) & (self.df["date"] <= pe) & (self.df["amount"] < 0)]
            if cat:
                prev = prev[prev["category"] == cat]
            if merchant:
                prev = prev[self.mkeys.loc[prev.index] == merchant]
            pt = -prev["amount"].sum()
            if pt > 0:
                text += f" That is {abs(total / pt - 1):.0%} {'more' if total > pt else 'less'} than the previous period ({money(pt)})."
        tbl = None
        if len(exp):
            tbl = exp.assign(spend=-exp["amount"]).nlargest(5, "spend")[["date", "description", "spend", "category"]]
            tbl["date"] = tbl["date"].dt.date
        else:
            text = f"I found no matching transactions {self._when(period)}."
        return Answer(text, tbl, facts={"total": float(total), "n": len(exp)})

    @staticmethod
    def _cap(t: str) -> str:
        return t[:1].upper() + t[1:]

    @staticmethod
    def _when(period) -> str:
        if period is None:
            return "overall"
        label = period[2]
        return label if label.startswith(("so far", "the last", "yesterday", "today")) else f"in {label}"

    def _h_income(self, q, period, cat, merchant) -> Answer:
        period = period or self._default_month()
        d = self._slice(period)
        inc = d[d["amount"] > 0]
        tbl = inc.groupby("description")["amount"].sum().nlargest(5).rename_axis("source").reset_index()
        return Answer(f"Your income {self._when(period)} was **{money(inc['amount'].sum())}** from {len(inc)} deposit(s).",
                      tbl if len(tbl) else None, facts={"income": float(inc["amount"].sum())})

    def _h_count(self, q, period, cat, merchant) -> Answer:
        period = period or self._default_month()
        d = self._slice(period)
        d = d[d["amount"] < 0]
        if cat:
            d = d[d["category"] == cat]
        if merchant:
            d = d[self.mkeys.loc[d.index] == merchant]
        return Answer(f"There were **{len(d)}** matching transactions {self._when(period)}.", facts={"n": len(d)})

    def _h_categories(self, q, period, cat, merchant) -> Answer:
        period = period or self._default_month()
        by = self._spend_by_cat(self._slice(period)).sort_values(ascending=False)
        if by.empty:
            return Answer("No spending found for that period.")
        share = by / by.sum()
        tbl = pd.DataFrame({"category": by.index, "spent": by.values, "share": [f"{x:.0%}" for x in share]}).head(8)
        return Answer(f"Most of your money {self._when(period)} went to **{by.index[0]}** ({money(by.iloc[0])}, {share.iloc[0]:.0%}), "
                      f"then **{by.index[1]}** ({money(by.iloc[1])}) and **{by.index[2]}** ({money(by.iloc[2])}).", tbl,
                      facts={"top": by.index[0]})

    def _h_merchants(self, q, period, cat, merchant) -> Answer:
        from .insights import top_merchants
        period = period or self._default_month()
        tm = top_merchants(self._slice(period), 5)
        if tm.empty:
            return Answer("No spending found for that period.")
        t = tm.assign(total=tm["total"].map(money))
        return Answer(f"Your top merchant {self._when(period)} was **{tm.iloc[0]['merchant']}** ({money(tm.iloc[0]['total'])}).", t)

    def _h_biggest(self, q, period, cat, merchant) -> Answer:
        period = period or self._default_month()
        d = self._slice(period)
        d = d[d["amount"] < 0]
        if cat:
            d = d[d["category"] == cat]
        if d.empty:
            return Answer("No matching expenses found.")
        top = d.assign(spend=-d["amount"]).nlargest(5, "spend")[["date", "description", "spend", "category"]]
        top["date"] = top["date"].dt.date
        r = top.iloc[0]
        return Answer(f"Your biggest expense {self._when(period)} was **{money(r['spend'])}** ({r['description']}, {r['category']}).", top)

    def _h_compare(self, q, period, cat, merchant) -> Answer:
        period = period or self._default_month()
        ps, pe, plabel = self._previous(period)
        cur = self._spend_by_cat(self._slice(period))
        prev = self._spend_by_cat(self.df[(self.df["date"] >= ps) & (self.df["date"] <= pe)])
        both = pd.DataFrame({"current": cur, "previous": prev}).fillna(0.0)
        both = both.drop(index="Income", errors="ignore")
        if cat and cat in both.index:
            both = both.loc[[cat]]
        both["change"] = both["current"] - both["previous"]
        tc, tp = both["current"].sum(), both["previous"].sum()
        word = "more" if tc > tp else "less"
        text = (f"{self._cap(self._when(period))} you spent **{money(tc)}** versus **{money(tp)}** in {plabel}: "
                f"{money(abs(tc - tp))} {word}" + (f" ({abs(tc / tp - 1):.0%})." if tp else "."))
        tbl = both.sort_values("change", key=abs, ascending=False).head(6).reset_index().rename(columns={"index": "category"})
        return Answer(text, tbl, facts={"current": float(tc), "previous": float(tp)})

    def _h_why(self, q, period, cat, merchant) -> Answer:
        if period is None:
            cur = self.as_of.to_period("M") - 1
            period = (cur.to_timestamp(), cur.to_timestamp(how="end").normalize(), cur.strftime("%B %Y"))
        ps, pe, plabel = self._previous(period)
        d_cur = self._slice(period)
        cur = self._spend_by_cat(d_cur)
        prev = self._spend_by_cat(self.df[(self.df["date"] >= ps) & (self.df["date"] <= pe)])
        diff = (cur.sub(prev, fill_value=0.0)).drop(index="Income", errors="ignore")
        tc, tp = cur.drop(index="Income", errors="ignore").sum(), prev.drop(index="Income", errors="ignore").sum()
        if diff.empty:
            return Answer("I do not have enough data to compare those periods.")
        drivers = diff.reindex(diff.abs().sort_values(ascending=False).index).head(3)
        parts = [f"**{c}** ({'+' if v > 0 else '-'}{money(abs(v))})" for c, v in drivers.items()]
        direction = "rose" if tc > tp else "fell"
        text = (f"Spending {direction} from {money(tp)} to **{money(tc)}** ({period[2]} vs {plabel}). "
                f"The biggest drivers were {', '.join(parts)}.")
        top_cat = drivers.index[0]
        big = d_cur[(d_cur["category"] == top_cat) & (d_cur["amount"] < 0)]
        if len(big):
            r = big.assign(spend=-big["amount"]).nlargest(1, "spend").iloc[0]
            text += f" The largest single item in {top_cat} was {money(r['spend'])} ({r['description']})."
        flagged = self._slice(period, self.det)
        flagged = flagged[flagged["is_anomaly"]]
        if len(flagged):
            text += f" Note: {len(flagged)} unusual transaction(s) in that period may explain part of the change."
        tbl = diff.rename("change").reset_index().rename(columns={"index": "category"}) \
            .sort_values("change", key=abs, ascending=False).head(6)
        return Answer(text, tbl, facts={"current": float(tc), "previous": float(tp)})

    def _h_savings(self, q, period, cat, merchant) -> Answer:
        if period is None:
            cur = self.as_of.to_period("M")
            period = ((cur - 6).to_timestamp(), (cur - 1).to_timestamp(how="end").normalize(), "the last 6 months")
        d = self._slice(period)
        inc, exp = d[d["amount"] > 0]["amount"].sum(), -d[d["amount"] < 0]["amount"].sum()
        net = inc - exp
        rate = net / inc if inc else 0.0
        verdict = "above" if rate >= 0.20 else "below"
        text = (f"Over {period[2]} you earned **{money(inc)}**, spent **{money(exp)}** and saved **{money(net)}** "
                f"(**{rate:.0%}** of income, {verdict} the common 20% target).")
        fl = self._slice(period, self.det)
        fl = fl[fl["is_anomaly"] & (fl["amount"] < 0)]
        if len(fl):
            odd = -fl["amount"].sum()
            alt = (net + odd) / inc if inc else 0.0
            text += (f" That includes {len(fl)} flagged unusual charge(s) worth {money(odd)}; without them your savings "
                     f"rate would have been {alt:.0%}.")
        return Answer(text, facts={"net": float(net), "rate": float(rate)})

    def _h_forecast(self, q, period, cat, merchant) -> Answer:
        if self.fc is None or len(self.fc) == 0:
            return Answer("I need at least 4 complete months of history before I can forecast. Import more statements first.")
        first = self.fc[self.fc["month"] == self.fc["month"].min()]
        month = first["month"].iloc[0]
        if cat and cat in set(first["category"]):
            r = first[first["category"] == cat].iloc[0]
            return Answer(f"I expect you to spend about **{money(r['forecast'])}** on **{cat}** in {month.strftime('%B %Y')} "
                          f"(80% range {money(r['lo'])} to {money(r['hi'])}).", facts={"forecast": float(r["forecast"])})
        tbl = first.sort_values("forecast", ascending=False).head(6)[["category", "forecast", "lo", "hi"]].round(0)
        return Answer(f"I forecast total spending of about **{money(first['forecast'].sum())}** for {month.strftime('%B %Y')}. "
                      "Biggest categories are below (lo/hi = 80% range).", tbl, facts={"forecast": float(first["forecast"].sum())})

    def _h_budget(self, q, period, cat, merchant) -> Answer:
        if self.budgets:
            prog = B.month_progress(self.df, self.budgets, self.as_of)
            bad = prog[prog["status"] != "On track"]
            tbl = prog.assign(limit=prog["limit"].round(0), spent=prog["spent"].round(0), projected=prog["projected"].round(0))[
                ["category", "limit", "spent", "projected", "status"]]
            if cat:
                tbl = tbl[tbl["category"] == cat]
            if bad.empty:
                return Answer("You are **on track** in every category so far this month.", tbl)
            names = ", ".join(f"{r.category} ({r.status.lower()})" for r in bad.itertuples())
            return Answer(f"Heads up - {len(bad)} categor{'y' if len(bad) == 1 else 'ies'} need attention: {names}.", tbl)
        table, s = B.suggest_budgets(self.clean, self.as_of)
        return Answer(f"You have not saved budgets yet. For a 20% savings target I suggest a total monthly budget of "
                      f"**{money(s['total_budget'])}** (income about {money(s['income'])}). Save them on the Budget page to track progress.",
                      table.assign(avg_monthly=table["avg_monthly"].round(0), suggested_limit=table["suggested_limit"].round(0))[
                          ["category", "avg_monthly", "suggested_limit"]].head(6))

    def _h_anomalies(self, q, period, cat, merchant) -> Answer:
        d = self._slice(period) if period else self.det[self.det["date"] >= self.as_of - pd.Timedelta(days=90)]
        if period:
            d = self._slice(period, self.det)
        f = d[d["is_anomaly"]].sort_values("anomaly_score", ascending=False)
        if f.empty:
            return Answer("No suspicious transactions found in that window.")
        t = f.head(5)[["date", "description", "amount", "anomaly_level", "anomaly_reason"]].copy()
        t["date"] = t["date"].dt.date
        return Answer(f"I flagged **{len(f)}** unusual transaction(s) ({int((f['anomaly_level'] == 'High').sum())} high severity). "
                      "The most suspicious are below.", t, facts={"n": len(f)})

    def _h_subscriptions(self, q, period, cat, merchant) -> Answer:
        rec = detect_recurring(self.clean)
        if rec.empty:
            return Answer("I could not detect any recurring payments yet.")
        t = rec.assign(avg_amount=rec["avg_amount"].map(money), annual_cost=rec["annual_cost"].map(money))[
            ["merchant", "avg_amount", "annual_cost"]]
        return Answer(f"I found **{len(rec)}** recurring payments costing about **{money(rec['annual_cost'].sum())} a year**.", t)

    def _h_health(self, q, period, cat, merchant) -> Answer:
        hs = B.health_score(self.clean, self.as_of, self.det)
        return Answer(f"Your financial health score is **{hs['score']}/100** ({hs.get('grade', '')}). "
                      f"Savings rate over recent months: {hs.get('savings_rate', 0):.0%}.", facts={"score": hs["score"]})


# ------------------------------------------------------------------- optional LLM layer
def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def _call_anthropic(system: str, user: str, api_key: str, model: str, timeout: int = 25) -> str:
    body = json.dumps({"model": model, "max_tokens": 400, "system": system,
                       "messages": [{"role": "user", "content": user}]}).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, method="POST", headers={
        "content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()


LLM_SYSTEM = ("You are FinSight, a careful personal-finance assistant. Answer the user's question using ONLY the FACTS "
              "provided; never invent numbers. If the facts do not answer the question, say so. Keep it under 120 words, "
              "plain language, amounts in PKR, and end with at most one practical tip when the facts support it.")


def llm_rephrase(question: str, answer: Answer, model: str | None = None) -> str | None:
    """Return a friendlier phrasing of an already-computed answer, or None if unavailable/failed."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    facts = answer.text + ("\n\n" + answer.table.head(6).to_markdown(index=False) if answer.table is not None else "")
    try:
        return _call_anthropic(LLM_SYSTEM, f"Question: {question}\n\nFACTS (computed by the app, trusted):\n{facts}", key,
                               model or os.environ.get("FINSIGHT_LLM_MODEL", "claude-sonnet-5-5")) or None
    except Exception:
        return None
