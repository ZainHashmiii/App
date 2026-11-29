"""SQLite persistence layer (parameterised queries only)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from .config import DB_PATH, LABEL_DEMO

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    date               TEXT    NOT NULL,
    description        TEXT    NOT NULL,
    amount             REAL    NOT NULL,          -- negative = expense, positive = income
    category           TEXT    NOT NULL,
    confidence         REAL    NOT NULL DEFAULT 1.0,
    label_source       TEXT    NOT NULL DEFAULT 'demo',   -- demo | user | model
    created_at         TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date);
CREATE INDEX IF NOT EXISTS idx_tx_cat  ON transactions(category);

CREATE TABLE IF NOT EXISTS budgets (
    category      TEXT PRIMARY KEY,
    monthly_limit REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS goals (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    target   REAL NOT NULL,
    saved    REAL NOT NULL DEFAULT 0,
    deadline TEXT NOT NULL
);
"""


@contextmanager
def connect(path: Path | str = DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(path: Path | str = DB_PATH) -> None:
    with connect(path) as con:
        con.executescript(SCHEMA)


def is_empty(path: Path | str = DB_PATH) -> bool:
    init_db(path)
    with connect(path) as con:
        return con.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


def insert_transactions(df: pd.DataFrame, path: Path | str = DB_PATH,
                        label_source: str = LABEL_DEMO) -> int:
    """Insert rows. Needs date, description, amount, category; confidence/label_source optional."""
    init_db(path)
    rows = []
    for r in df.itertuples(index=False):
        rows.append((pd.Timestamp(r.date).strftime("%Y-%m-%d"), str(r.description), float(r.amount),
                     str(r.category), float(getattr(r, "confidence", 1.0)),
                     str(getattr(r, "label_source", label_source))))
    with connect(path) as con:
        con.executemany("INSERT INTO transactions(date,description,amount,category,confidence,label_source) "
                        "VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def load_transactions(path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(path)
    with connect(path) as con:
        df = pd.read_sql_query("SELECT id,date,description,amount,category,confidence,label_source "
                               "FROM transactions ORDER BY date, id", con)
    df["date"] = pd.to_datetime(df["date"])
    return df


def update_category(tx_id: int, category: str, path: Path | str = DB_PATH, label_source: str = "user") -> None:
    with connect(path) as con:
        con.execute("UPDATE transactions SET category=?, confidence=1.0, label_source=? WHERE id=?",
                    (category, label_source, int(tx_id)))


def delete_transaction(tx_id: int, path: Path | str = DB_PATH) -> None:
    with connect(path) as con:
        con.execute("DELETE FROM transactions WHERE id=?", (int(tx_id),))


def reset(path: Path | str = DB_PATH) -> None:
    init_db(path)
    with connect(path) as con:
        con.executescript("DELETE FROM transactions; DELETE FROM budgets; DELETE FROM goals;")


# ---- budgets & goals ----
def save_budgets(budgets: dict[str, float], path: Path | str = DB_PATH) -> None:
    init_db(path)
    with connect(path) as con:
        con.executemany("INSERT INTO budgets(category,monthly_limit) VALUES(?,?) "
                        "ON CONFLICT(category) DO UPDATE SET monthly_limit=excluded.monthly_limit",
                        [(k, float(v)) for k, v in budgets.items()])


def load_budgets(path: Path | str = DB_PATH) -> dict[str, float]:
    init_db(path)
    with connect(path) as con:
        return {r["category"]: r["monthly_limit"] for r in con.execute("SELECT * FROM budgets")}


def add_goal(name: str, target: float, saved: float, deadline: str, path: Path | str = DB_PATH) -> None:
    init_db(path)
    with connect(path) as con:
        con.execute("INSERT INTO goals(name,target,saved,deadline) VALUES (?,?,?,?)",
                    (name, float(target), float(saved), deadline))


def load_goals(path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(path)
    with connect(path) as con:
        return pd.read_sql_query("SELECT * FROM goals ORDER BY deadline", con)


def delete_goal(goal_id: int, path: Path | str = DB_PATH) -> None:
    with connect(path) as con:
        con.execute("DELETE FROM goals WHERE id=?", (int(goal_id),))
