"""Reproducible evaluation of every AI component.   Run:  python scripts/evaluate.py

Writes reports/evaluation.md, reports/metrics.json and reports/confusion_matrix.png
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, train_test_split

from finance_ai import anomaly as A
from finance_ai import forecast as F
from finance_ai.categorizer import (TransactionCategorizer, _lexicon_tokens, _pipeline, clean, featurize,
                                    merchant_key)
from finance_ai.config import REPORT_DIR, REVIEW_THRESHOLD
from finance_ai.data_gen import generate_transactions

AS_OF = pd.Timestamp("2026-10-22")
SEEDS = [42, 1, 2, 3, 4]


def _prep_text(d, a):
    return clean(d)


def _prep_lex(d, a):
    t = clean(d)
    return (t + " " + " ".join(_lexicon_tokens(t.split()))).strip()


ABLATION = [("Text only (TF-IDF)", _prep_text), ("+ generic-word lexicon", _prep_lex),
            ("+ lexicon + amount sign/size (final)", featurize)]


def ablation(tx: pd.DataFrame) -> pd.DataFrame:
    """Does each ingredient earn its place?  Random split vs unseen-merchant split, Logistic Regression."""
    rows = []
    groups = tx["description"].map(merchant_key).to_numpy()
    y = tx["category"].to_numpy()
    for name, fn in ABLATION:
        X = np.array([fn(d, a) for d, a in zip(tx["description"], tx["amount"])], dtype=object)
        tr, te = train_test_split(np.arange(len(tx)), test_size=0.25, stratify=y, random_state=11)
        rand = accuracy_score(y[te], _pipeline("Logistic Regression").fit(list(X[tr]), y[tr]).predict(list(X[te])))
        hit, tot = 0, 0
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            m = _pipeline("Logistic Regression").fit(list(X[tr]), y[tr])
            hit += (m.predict(list(X[te])) == y[te]).sum()
            tot += len(te)
        rows.append({"Model inputs": name, "Random-split accuracy": rand, "Unseen-merchant accuracy": hit / tot})
    return pd.DataFrame(rows)


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    raw = generate_transactions(end=AS_OF.date(), seed=42)
    tx = raw.drop(columns=["injected_anomaly"])
    out: dict = {}

    # ---- 1. categoriser ----
    cat = TransactionCategorizer()
    cmp_ = cat.compare_models(tx)
    cat.fit(tx, select_best=False)
    m = cat.evaluate_holdout(tx)
    st = cat.stress_test(tx)
    abl = ablation(tx)
    out["categorizer"] = {"selected": cat.model_name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                          "auto_accept_coverage": m["auto_accept_coverage"],
                          "auto_accept_accuracy": m["auto_accept_accuracy"], "n_test": m["n_test"], "ece": m["ece"],
                          "unseen_merchant_accuracy": st["accuracy"],
                          "unseen_auto_accept_coverage": st["auto_accept_coverage"],
                          "unseen_auto_accept_accuracy": st["auto_accept_accuracy"], "unseen_ece": st["ece"]}
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = np.array(m["confusion"])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(m["labels"])), m["labels"], rotation=60, ha="right")
    ax.set_yticks(range(len(m["labels"])), m["labels"])
    for i in range(len(cm)):
        for j in range(len(cm)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Categoriser - confusion matrix (held-out 25%)")
    fig.tight_layout(); fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    # ---- 2. anomaly detection across several independent datasets ----
    rows = []
    for s in SEEDS:
        r = generate_transactions(end=AS_OF.date(), seed=s)
        rows.append(A.evaluate(A.detect(r.drop(columns=["injected_anomaly"])), r["injected_anomaly"]))
    an = pd.DataFrame(rows)
    out["anomaly"] = {"seeds": SEEDS, "precision_mean": an.precision.mean(), "recall_mean": an.recall.mean(),
                      "f1_mean": an.f1.mean(), "f1_min": an.f1.min()}

    # ---- 3. forecasting (on anomaly-cleaned history) ----
    clean = A.clean_history(A.detect(tx))
    fc, board, best = F.forecast(clean, as_of=AS_OF)
    out["forecast"] = {"best_model": best, "wmape_best": float(board.loc[0, "wMAPE %"]),
                       "wmape_naive": float(board.loc[board.Model == "Naive (last month)", "wMAPE %"].iloc[0]),
                       "total_error_best_pct": float(board.loc[0, "Total-spend error %"])}

    (REPORT_DIR / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    md = ["# FinSight AI - evaluation report", "",
          f"Data: {len(tx)} synthetic transactions, {tx.date.min():%b %Y} - {tx.date.max():%b %Y}. "
          "All numbers are reproducible with `python scripts/evaluate.py`.", "",
          "## 1. Transaction categoriser", "", cmp_.round(4).to_markdown(index=False), "",
          f"Held-out (25%, n={m['n_test']}): accuracy **{m['accuracy']:.1%}**, macro-F1 **{m['macro_f1']:.3f}**.  ",
          f"Auto-accepting predictions with confidence >= {REVIEW_THRESHOLD:.0%} covers **{m['auto_accept_coverage']:.1%}** "
          f"of transactions at **{m['auto_accept_accuracy']:.1%}** accuracy; the rest go to the review queue.", "",
          "![confusion](confusion_matrix.png)", "",
          "### Ablation: does each ingredient help?", "", abl.round(3).to_markdown(index=False), "",
          "### Stress test: merchants never seen in training (group cross-validation)", "",
          f"Accuracy **{st['accuracy']:.1%}** overall. Auto-accepting confidence >= {REVIEW_THRESHOLD:.0%} covers "
          f"**{st['auto_accept_coverage']:.1%}** of transactions at **{st['auto_accept_accuracy']:.1%}** accuracy; "
          f"**{st['review_queue_rate']:.1%}** go to the human review queue. Calibration error (ECE): held-out "
          f"{m['ece']:.3f}, unseen merchants {st['ece']:.3f}.", "",
          pd.DataFrame(st["calibration"]).round(3).to_markdown(index=False), "",
          "## 2. Anomaly detection (20 injected anomalies per dataset)", "", an.round(3).assign(seed=SEEDS).to_markdown(index=False), "",
          f"Mean precision **{an.precision.mean():.1%}**, mean recall **{an.recall.mean():.1%}**, mean F1 **{an.f1.mean():.3f}**.", "",
          "## 3. Forecasting (rolling-origin backtest, last 6 months)", "", board.round(1).to_markdown(index=False), "",
          f"Winner: **{best}**. Weighted MAPE across categories {board.loc[0, 'wMAPE %']:.1f}% versus "
          f"{out['forecast']['wmape_naive']:.1f}% for the naive baseline; total-spend error {board.loc[0, 'Total-spend error %']:.1f}%.",
          "Category-level error is high because several categories are lumpy by nature (fuel, semester fees); "
          "total-spend error is the more useful headline.", "",
          "## Caveats", "",
          "- The data is synthetic, so scores show the engineering works, not how it will do on every real bank statement.",
          "- Brand-only merchant names the model has never seen (no generic words, no telling amount) are still hard: "
          "that is what the review queue and the correction memory are for.",
          "- Anomalies are injected by the generator; real fraud is more varied.",
          "- Forecasts use ~17 months of history, so intervals are wide by design."]
    (REPORT_DIR / "evaluation.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
