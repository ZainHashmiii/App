import pandas as pd
import pytest

from finance_ai import anomaly as A
from finance_ai import forecast as F
from finance_ai.assistant import FinanceAssistant, detect_intent, find_category, llm_rephrase, parse_period
from conftest import AS_OF


@pytest.fixture(scope="module")
def bot(tx):
    det = A.detect(tx)
    clean = A.clean_history(det)
    fc, _, _ = F.forecast(clean, as_of=AS_OF)
    return FinanceAssistant(tx, clean, det, fc, AS_OF)


@pytest.mark.parametrize("q,intent", [
    ("How much did I spend on dining last month?", "spend"), ("why did my spending go up", "why"),
    ("biggest expenses this month", "biggest"), ("compare this month with last month", "compare"),
    ("what will I spend next month", "forecast"), ("any suspicious transactions", "anomalies"),
    ("which subscriptions do I have", "subscriptions"), ("how much did I save", "savings"),
    ("where does most of my money go", "categories"), ("am I on track with my budget", "budget"),
    ("what is my financial health score", "health"), ("asdf qwerty", "help")])
def test_intents(q, intent):
    assert detect_intent(q) == intent


def test_periods():
    s, e, _ = parse_period("last month", AS_OF)
    assert (s, e) == (pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30"))
    s, e, _ = parse_period("spending in august", AS_OF)
    assert (s.month, e.month, s.year) == (8, 8, 2026)
    s, e, _ = parse_period("during may 2026", AS_OF)
    assert (s.month, s.year) == (5, 2026)
    s, e, lab = parse_period("over the last 3 months", AS_OF)
    assert (s, e) == (pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-30"))
    assert parse_period("hello there", AS_OF) is None
    assert parse_period("may I know my spending", AS_OF) is None            # modal verb, not the month


def test_categories():
    assert find_category("how much on petrol") == "Transport"
    assert find_category("my restaurant bills") == "Dining"
    assert find_category("rent") == "Rent & Housing"


def test_spend_answer_matches_pandas(bot, tx):
    a = bot.ask("How much did I spend on dining last month?")
    d = tx[(tx.category == "Dining") & (tx.date.between("2026-09-01", "2026-09-30 23:59")) & (tx.amount < 0)]
    assert a.facts["total"] == pytest.approx(-d.amount.sum()) and a.facts["n"] == len(d)


def test_merchant_question(bot, tx):
    a = bot.ask("how much did I spend at Careem this year")
    d = tx[(tx.description.str.upper().str.contains("CAREEM")) & (tx.date.dt.year == 2026) & (tx.amount < 0)]
    assert a.facts["total"] == pytest.approx(-d.amount.sum())


def test_why_names_biggest_driver(bot):
    a = bot.ask("Why did my spending change last month?")
    assert a.intent == "why" and "Education" in a.text                     # September semester fee
    assert a.table is not None and len(a.table) >= 3


def test_forecast_and_compare_and_savings(bot):
    assert bot.ask("what will I spend next month").facts["forecast"] > 0
    c = bot.ask("compare this month with last month")
    assert c.facts["current"] >= 0 and c.facts["previous"] > 0
    s = bot.ask("how much did I save over the last 6 months")
    assert "%" in s.text and "rate" in s.facts


def test_unknown_question_returns_help(bot):
    a = bot.ask("sing me a song")
    assert a.intent == "help" and "How much did I spend" in a.text
    assert bot.ask("").intent == "help"


def test_llm_layer_degrades_gracefully(bot, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm_rephrase("q", bot.ask("what will I spend next month")) is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    import finance_ai.assistant as asst
    seen = {}
    def fake(system, user, key, model, timeout=25):
        seen.update(system=system, user=user)
        return "Friendly answer"
    monkeypatch.setattr(asst, "_call_anthropic", fake)
    ans = bot.ask("any suspicious transactions")
    assert llm_rephrase("any suspicious transactions", ans) == "Friendly answer"
    assert "ONLY" in seen["system"] and "FACTS" in seen["user"] and len(seen["user"]) < 4000   # facts only, not the statement
    monkeypatch.setattr(asst, "_call_anthropic", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    assert llm_rephrase("q", ans) is None
