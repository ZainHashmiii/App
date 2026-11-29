import pandas as pd
import pytest

from finance_ai import db, pipeline


@pytest.fixture()
def env(tmp_path, tx):
    dbp, mp = tmp_path / "f.db", tmp_path / "m.joblib"
    db.insert_transactions(tx, dbp)
    model = pipeline.retrain(dbp, mp, select_best=False, stress=False)
    return dbp, mp, model


def test_import_csv_auto_categorises_and_stores(env):
    dbp, _, model = env
    before = len(db.load_transactions(dbp))
    raw = pd.DataFrame({"Date": ["2026-10-20", "2026-10-21"], "Description": ["IMTIAZ SUPER MARKET", "QWXZ LTD"],
                        "Amount": ["-5,400", "-300"]})
    res, info = pipeline.import_transactions(raw, model, dbp)
    assert len(db.load_transactions(dbp)) == before + 2 and info["imported"] == 2
    assert res.loc[0, "category"] == "Groceries" and bool(res.loc[1, "needs_review"])


def test_reimporting_same_file_creates_no_duplicates(env):
    dbp, _, model = env
    raw = pd.DataFrame({"date": ["2026-10-20", "2026-10-20", "2026-10-21"], "description": ["KFC", "KFC", "NETFLIX"],
                        "amount": [-900, -900, -1500]})
    _, first = pipeline.import_transactions(raw, model, dbp)
    n = len(db.load_transactions(dbp))
    _, second = pipeline.import_transactions(raw, model, dbp)
    assert first["imported"] == 3 and second["imported"] == 0 and second["duplicates_skipped"] == 3
    assert len(db.load_transactions(dbp)) == n


def test_two_identical_charges_in_one_file_are_both_kept(env):
    dbp, _, model = env
    raw = pd.DataFrame({"date": ["2026-10-20"] * 2, "description": ["KFC LHR"] * 2, "amount": [-900, -900]})
    _, info = pipeline.import_transactions(raw, model, dbp)
    assert info["imported"] == 2


def test_import_rejects_bad_csv(env):
    dbp, _, model = env
    with pytest.raises(ValueError, match="Could not find"):
        pipeline.import_transactions(pd.DataFrame({"foo": [1]}), model, dbp)
    with pytest.raises(ValueError, match="No valid rows"):
        pipeline.import_transactions(pd.DataFrame({"date": ["x"], "description": ["a"], "amount": ["y"]}), model, dbp)


def test_user_correction_is_learned_after_retrain(env):
    dbp, mp, model = env
    pipeline.import_transactions(pd.DataFrame({"date": ["2026-10-21"], "description": ["QWXZ LTD"], "amount": [-300]}),
                                 model, dbp)
    row = db.load_transactions(dbp).query("description == 'QWXZ LTD'").iloc[0]
    db.update_category(int(row.id), "Health", dbp)
    model2 = pipeline.retrain(dbp, mp, select_best=False, stress=False)
    assert model2.predict(["QWXZ LTD"]).loc[0, "category"] == "Health"
