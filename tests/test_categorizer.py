import pytest

from finance_ai.categorizer import TransactionCategorizer, clean, merchant_key


@pytest.fixture(scope="module")
def model(tx):
    return TransactionCategorizer().fit(tx, select_best=False)


def test_clean_strips_digits_and_noise():
    assert clean("POS PURCHASE IMTIAZ SUPER MARKET LHR REF123456") == "purchase imtiaz super market"
    assert merchant_key("DEBIT CARD KFC LAHORE REF9") == "kfc"


def test_holdout_accuracy(model, tx):
    m = model.evaluate_holdout(tx)
    assert m["accuracy"] > 0.93 and m["macro_f1"] > 0.90
    assert m["auto_accept_accuracy"] > m["accuracy"] - 0.001          # confidence is informative


def test_known_merchants(model):
    p = model.predict(["POS PURCHASE FOODPANDA PANDAMART LHR", "IBFT TO USMAN GHANI",
                       "careem ride 5521", "NETFLIX"])
    assert list(p["category"]) == ["Groceries", "Transfers", "Transport", "Entertainment"]


def test_unseen_gibberish_goes_to_review(model):
    p = model.predict(["MISC PAYMENT REF99", "QWXZ LTD"])
    assert p["needs_review"].all()


def test_user_correction_memory_overrides(model, tx):
    desc = "QWXZ LTD"
    model.remember(desc, "Health")
    p = model.predict([desc]).iloc[0]
    assert p["category"] == "Health" and p["confidence"] == 1.0
    model.memory.clear()


def test_explanation_points_at_merchant_words(model):
    ex = model.explain("POS PURCHASE IMTIAZ SUPER MARKET LHR")
    assert ex.iloc[0]["word"] in {"imtiaz", "super", "market"}
    assert ex.attrs["predicted"] == "Groceries"


def test_model_comparison_selects_best(tx):
    m = TransactionCategorizer()
    board = m.compare_models(tx, n_splits=3)
    assert m.model_name == board.iloc[0]["Model"] and len(board) == 3


def test_lexicon_and_amount_help_with_unseen_merchants(model):
    # none of these brand names exist in training; the generic words / amount sign carry the decision
    p = model.predict(["NOOR PHARMACY ICHRA", "ZAIB CLINIC", "CITY GAS STATION", "ABC TUITION ACADEMY"],
                      [-1500, -3000, -4000, -8000])
    assert list(p["category"]) == ["Health", "Health", "Transport", "Education"]
    inc = model.predict(["QWXZ GLOBAL"], [95000]).iloc[0]
    assert inc["category"] in ("Income", "Transfers")                      # money in is never "Shopping"
    out = model.predict(["SALARY CREDIT"], [-500]).iloc[0]
    assert out["category"] != "Income"                                    # money out is never Income


def test_stress_test_beats_chance_and_is_calibrated_ish(tx):
    m = TransactionCategorizer().fit(tx, select_best=False)
    st = m.stress_test(tx)
    assert st["accuracy"] > 0.5                                  # chance is ~1/12
    assert st["auto_accept_accuracy"] > st["accuracy"]            # confidence carries information
    assert 0 <= st["ece"] < 0.2 and st["n_merchants"] > 30
    assert m.metrics == {} or m.metrics["ece"] < 0.08


def test_calibration_table_perfect_case():
    from finance_ai.categorizer import calibration_table
    t, ece = calibration_table(["a"] * 10, ["a"] * 10, [1.0] * 10)
    assert ece == pytest.approx(0.0, abs=1e-9) and t.iloc[0]["actual accuracy"] == 1.0
