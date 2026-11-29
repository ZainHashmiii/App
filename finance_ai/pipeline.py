"""Glue between storage and the AI engines (used by the dashboard and the CLI)."""
from __future__ import annotations

import datetime as dt
from functools import lru_cache

import pandas as pd

from . import db, ingest
from .categorizer import TransactionCategorizer
from .config import DB_PATH, LABEL_DEMO, LABEL_MODEL, LABEL_USER, MODEL_PATH
from .data_gen import generate_transactions


def bootstrap(db_path=DB_PATH, model_path=MODEL_PATH, force: bool = False, seed: int = 42) -> None:
    """Create demo history + trained model on first run."""
    if force:
        db.reset(db_path)
    if db.is_empty(db_path):
        demo = generate_transactions(seed=seed).drop(columns=["injected_anomaly"])
        db.insert_transactions(demo, db_path, label_source=LABEL_DEMO)
        force = True
    if force or not model_path.exists():
        retrain(db_path, model_path)


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label_source"].isin([LABEL_DEMO, LABEL_USER])]


@lru_cache(maxsize=1)
def base_training() -> pd.DataFrame:
    """Built-in labelled history every new user starts from (so the AI works from day one)."""
    df = generate_transactions(end=dt.date(2026, 6, 30), seed=7, inject_anomalies=False)
    df = df.drop(columns=["injected_anomaly"], errors="ignore")
    df["label_source"] = LABEL_DEMO
    return df


def retrain(db_path=DB_PATH, model_path=MODEL_PATH, select_best: bool = True, stress: bool = True,
            extra: pd.DataFrame | None = None, stress_from: dict | None = None) -> TransactionCategorizer:
    """(Re)train on all trusted labels = optional built-in history + stored history + user corrections.

    stress_from: reuse an already-computed stress-test result instead of recomputing it (saves seconds)."""
    train = labelled(db.load_transactions(db_path))
    if extra is not None:
        train = pd.concat([extra[["date", "description", "amount", "category", "label_source"]],
                           train[["date", "description", "amount", "category", "label_source"]]], ignore_index=True)
    model = TransactionCategorizer().fit(train, select_best=select_best)
    model.evaluate_holdout(train)
    if stress_from is not None:
        model.stress = stress_from
    elif stress:
        model.stress_test(train)
    model.save(model_path)
    return model


def _keys(d: pd.DataFrame) -> pd.Series:
    return (d["date"].dt.strftime("%Y-%m-%d") + "|" + d["description"].astype(str).str.strip() + "|"
            + d["amount"].astype(float).round(2).astype(str))


def import_transactions(raw: pd.DataFrame, model: TransactionCategorizer, db_path=DB_PATH,
                        positive_means_expense: bool = False) -> tuple[pd.DataFrame, dict]:
    """Parse any reasonable bank CSV, skip rows already stored, auto-categorise and save the rest.

    Returns (imported rows with predictions, info dict with the ingest report and counts)."""
    clean_df, rep = ingest.standardize(raw, positive_means_expense)
    existing = db.load_transactions(db_path)
    clean_df["_k"] = _keys(clean_df)
    clean_df["_occ"] = clean_df.groupby("_k").cumcount() + 1       # repeated identical rows are legitimate
    already = _keys(existing).value_counts() if len(existing) else pd.Series(dtype=int)
    keep = clean_df["_occ"] > clean_df["_k"].map(already).fillna(0)
    skipped = int((~keep).sum())
    new = clean_df[keep].drop(columns=["_k", "_occ"]).reset_index(drop=True)
    info = {"ingest": rep, "duplicates_skipped": skipped, "imported": len(new), "needs_review": 0}
    if new.empty:
        return new.assign(category=[], confidence=[], needs_review=[]), info
    pred = model.predict(new["description"], new["amount"])
    new["category"], new["confidence"] = pred["category"], pred["confidence"]
    new["label_source"] = [LABEL_USER if m else LABEL_MODEL for m in pred["from_memory"]]
    db.insert_transactions(new[["date", "description", "amount", "category", "confidence", "label_source"]], db_path)
    info["needs_review"] = int(pred["needs_review"].sum())
    return new.assign(needs_review=pred["needs_review"].to_numpy()), info
