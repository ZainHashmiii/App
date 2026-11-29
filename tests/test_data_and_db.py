import pandas as pd

from finance_ai import db
from finance_ai.data_gen import generate_transactions


def test_generator_is_reproducible():
    a = generate_transactions(end=pd.Timestamp("2026-06-30").date(), seed=5)
    b = generate_transactions(end=pd.Timestamp("2026-06-30").date(), seed=5)
    pd.testing.assert_frame_equal(a, b)


def test_generator_shape_and_signs(raw):
    assert {"date", "description", "amount", "category"} <= set(raw.columns)
    assert (raw.loc[raw.category == "Income", "amount"] > 0).all()
    assert (raw.loc[raw.category != "Income", "amount"] < 0).all()
    assert raw["injected_anomaly"].sum() == 20
    assert raw["date"].max() <= pd.Timestamp("2026-10-22")


def test_db_roundtrip_and_category_update(tmp_path, tx):
    path = tmp_path / "t.db"
    assert db.is_empty(path)
    db.insert_transactions(tx.head(50), path)
    loaded = db.load_transactions(path)
    assert len(loaded) == 50 and loaded["date"].dtype.kind == "M"
    db.update_category(int(loaded.id.iloc[0]), "Health", path)
    row = db.load_transactions(path).iloc[0]
    assert row["category"] == "Health" and row["label_source"] == "user"


def test_budgets_and_goals_persist(tmp_path):
    path = tmp_path / "t.db"
    db.save_budgets({"Dining": 5000.0}, path)
    db.save_budgets({"Dining": 6000.0, "Health": 1000.0}, path)      # upsert
    assert db.load_budgets(path) == {"Dining": 6000.0, "Health": 1000.0}
    db.add_goal("Laptop", 200000, 10000, "2027-06-01", path)
    assert len(db.load_goals(path)) == 1
