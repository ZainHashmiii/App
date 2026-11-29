"""AI transaction categoriser.

Pipeline
--------
raw bank text (+ amount) -> featurize() -> [char n-gram TF-IDF + word 1-2-gram TF-IDF] -> linear classifier

featurize() adds two kinds of *prior knowledge* so the model can handle merchants it has never seen:
  * a generic-word lexicon ("pharmacy", "petrol", "restaurant", "tuition"...) -> kw_<category> tokens
  * the amount's sign and order of magnitude -> sgn_/amt_ tokens (a Rs 80 ride is not a Rs 28,000 rent)

Other design points
  * Three candidate models are cross-validated and the best (macro-F1) is kept.
  * Every prediction carries a calibrated confidence; low-confidence rows go to a review queue.
  * A "correction memory" learns instantly from user fixes; the model is retrained on them too.
  * explain() uses occlusion (remove a word, watch the probability drop): model-agnostic and readable.
  * evaluate_holdout() = normal test; stress_test() = every test merchant is unseen (much harder).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import MODEL_PATH, REVIEW_THRESHOLD

_NOISE = {"ref", "trx", "tid", "pos", "lhr", "lahore", "pk", "txn"}

# Generic, brand-free vocabulary: the kind of knowledge any finance product ships with.
LEXICON: dict[str, str] = {
    "Groceries": "grocery groceries supermarket mart market store bazaar sabzi fruit vegetable bakery dairy meat mini",
    "Dining": "restaurant cafe coffee burger pizza grill bbq biryani karahi chai kitchen food dhaba tikka shawarma "
              "order delivery",
    "Transport": "petrol fuel pump station ride taxi cab metro bus toll parking motor trip",
    "Utilities": "electricity electric power gas water wapda bill sewerage",
    "Mobile & Internet": "mobile recharge load topup package internet broadband wifi fiber data sim",
    "Shopping": "fashion wear clothing clothes boutique shoes mall outlet shop online",
    "Entertainment": "cinema movie movies game games gaming subscription streaming music premium pass",
    "Health": "pharmacy pharma clinic hospital lab laboratory medical doctor dental gym fitness medicine membership",
    "Education": "university college school academy tuition course courses fee fees books library exam coaching",
    "Rent & Housing": "rent hostel maintenance landlord apartment society charges",
    "Transfers": "transfer ibft raast sent send remittance",
    "Income": "salary stipend payment received deposit withdrawal freelance",
}
_KW = {w: cat for cat, words in LEXICON.items() for w in words.split()}


def clean(text: str) -> str:
    """Normalise a messy bank description: lowercase, strip digits/refs/punctuation/noise words."""
    t = re.sub(r"\d+", " ", str(text).lower())
    t = re.sub(r"[^a-z&\s]", " ", t)
    return " ".join(w for w in t.split() if w not in _NOISE and len(w) > 1)


def merchant_key(text: str) -> str:
    """Stable merchant identifier = first two meaningful tokens (also used by anomaly detection)."""
    toks = [w for w in clean(text).split() if w not in {"debit", "card", "online", "purchase"}]
    return " ".join(toks[:2]) or "unknown"


def _lexicon_tokens(tokens: list[str]) -> list[str]:
    out = []
    for t in tokens:
        cat = _KW.get(t)
        if cat is None and len(t) >= 5:                       # 'pharma' -> 'pharmacy'
            cat = next((c for w, c in _KW.items() if len(w) >= 5 and w.startswith(t)), None)
        if cat:
            out.append("kw_" + re.sub(r"\W+", "", cat.lower()))
    return out


def featurize(text: str, amount=None) -> str:
    """Model input: cleaned text + lexicon tokens + amount tokens."""
    base = clean(text)
    extra = _lexicon_tokens(base.split())
    if amount is not None and not pd.isna(amount) and float(amount) != 0:
        a = abs(float(amount))
        extra += ["sgn_pos" if amount > 0 else "sgn_neg", f"amt_{int(np.floor(np.log10(a) * 3))}"]
    return (base + " " + " ".join(extra)).strip()


def _prep(descriptions, amounts=None) -> list[str]:
    descs = list(descriptions)
    amts = [None] * len(descs) if amounts is None else list(amounts)
    return [featurize(d, a) for d, a in zip(descs, amts)]


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
    ])


def _models() -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(C=20, max_iter=3000),
        "Linear SVM (calibrated)": CalibratedClassifierCV(LinearSVC(C=1.0), cv=3),
        "Complement Naive Bayes": ComplementNB(alpha=0.05),
    }


def _pipeline(name: str) -> Pipeline:
    return Pipeline([("features", _features()), ("clf", _models()[name])])


def calibration_table(y_true, y_pred, conf, bins=(0.0, 0.4, 0.6, 0.8, 0.95, 1.0001)) -> tuple[pd.DataFrame, float]:
    """Does 'confidence' mean what it says? Returns (per-bin table, expected calibration error)."""
    y_true, y_pred, conf = np.asarray(y_true), np.asarray(y_pred), np.asarray(conf)
    rows, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            acc, mc = float((y_true[m] == y_pred[m]).mean()), float(conf[m].mean())
            ece += m.mean() * abs(acc - mc)
            rows.append({"confidence bin": f"{lo:.0%}-{min(hi, 1.0):.0%}", "transactions": int(m.sum()),
                         "mean confidence": mc, "actual accuracy": acc})
    return pd.DataFrame(rows), float(ece)


def _amounts(df: pd.DataFrame):
    return df["amount"] if "amount" in df else None


@dataclass
class TransactionCategorizer:
    model_name: str = "Logistic Regression"
    pipeline: Pipeline | None = None
    memory: dict[str, str] = field(default_factory=dict)     # cleaned description -> user category
    comparison: pd.DataFrame | None = None
    metrics: dict = field(default_factory=dict)
    stress: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ training
    def compare_models(self, df: pd.DataFrame, n_splits: int = 5, seed: int = 7) -> pd.DataFrame:
        """Cross-validate every candidate; remember the winner by macro-F1."""
        X = _prep(df["description"], _amounts(df))
        y = df["category"]
        n_splits = max(2, min(n_splits, int(y.value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        rows = []
        for name in _models():
            t0 = time.perf_counter()
            pred = cross_val_predict(_pipeline(name), X, y, cv=cv)
            rows.append({"Model": name,
                         "Accuracy": accuracy_score(y, pred),
                         "Macro F1": f1_score(y, pred, average="macro"),
                         "Weighted F1": f1_score(y, pred, average="weighted"),
                         "CV time (s)": time.perf_counter() - t0})
        self.comparison = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)
        self.model_name = self.comparison.loc[0, "Model"]
        return self.comparison

    def fit(self, df: pd.DataFrame, select_best: bool = True) -> "TransactionCategorizer":
        if select_best:
            self.compare_models(df)
        self.pipeline = _pipeline(self.model_name).fit(_prep(df["description"], _amounts(df)), df["category"])
        user_rows = df[df["label_source"] == "user"] if "label_source" in df else df.iloc[0:0]
        self.build_memory(user_rows)
        return self

    def build_memory(self, user_rows: pd.DataFrame) -> None:
        """Exact-match memory of user corrections (most recent correction wins)."""
        self.memory = {clean(d): c for d, c in zip(user_rows["description"], user_rows["category"])} \
            if len(user_rows) else {}

    def remember(self, description: str, category: str) -> None:
        self.memory[clean(description)] = category

    # ---------------------------------------------------------------- inference
    def predict(self, descriptions, amounts=None) -> pd.DataFrame:
        """Return DataFrame[category, confidence, from_memory, top3, needs_review]."""
        assert self.pipeline is not None, "model not trained"
        descs = list(descriptions)
        keys = [clean(d) for d in descs]
        amts = None if amounts is None else list(amounts)
        proba = self.pipeline.predict_proba(_prep(descs, amts))
        classes = self.pipeline.classes_
        out = []
        for i, k in enumerate(keys):
            p = proba[i]
            if amts is not None and amts[i] is not None and not pd.isna(amts[i]) and amts[i] != 0:
                # Sign gating: money out can never be Income; money in can only be Income or Transfers.
                # Probabilities are NOT renormalised, so a forced choice shows up as low confidence -> review.
                ok = np.array([(c != "Income") if amts[i] < 0 else (c in ("Income", "Transfers")) for c in classes])
                if ok.any():
                    p = np.where(ok, p, 0.0)
            order = np.argsort(p)[::-1][:3]
            cat, conf = classes[order[0]], float(p[order[0]])
            from_mem = k in self.memory
            if from_mem:                                           # user knowledge beats the model
                cat, conf = self.memory[k], 1.0
            out.append({"category": cat, "confidence": conf, "from_memory": from_mem,
                        "top3": ", ".join(f"{classes[j]} ({p[j]:.0%})" for j in order),
                        "needs_review": conf < REVIEW_THRESHOLD})
        return pd.DataFrame(out)

    def explain(self, description: str, amount=None, top_k: int = 6) -> pd.DataFrame:
        """Occlusion explanation: how much does the confidence drop if a word is removed?"""
        assert self.pipeline is not None
        tokens = clean(description).split()
        if not tokens:
            return pd.DataFrame(columns=["word", "influence"])
        classes = list(self.pipeline.classes_)
        base = self.pipeline.predict_proba(_prep([" ".join(tokens)], [amount]))[0]
        k = int(np.argmax(base))
        variants = [" ".join(tokens[:i] + tokens[i + 1:]) for i in range(len(tokens))]
        probs = self.pipeline.predict_proba(_prep(variants, [amount] * len(variants)))[:, k]
        res = pd.DataFrame({"word": tokens, "influence": base[k] - probs})
        res.attrs["predicted"] = classes[k]
        return res.sort_values("influence", ascending=False).head(top_k).reset_index(drop=True)

    # --------------------------------------------------------------- evaluation
    def evaluate_holdout(self, df: pd.DataFrame, test_size: float = 0.25, seed: int = 11) -> dict:
        """Train on a stratified split and report held-out quality, incl. auto-accept coverage."""
        tr, te = train_test_split(df, test_size=test_size, stratify=df["category"], random_state=seed)
        model = _pipeline(self.model_name).fit(_prep(tr["description"], _amounts(tr)), tr["category"])
        proba = model.predict_proba(_prep(te["description"], _amounts(te)))
        pred = model.classes_[proba.argmax(1)]
        conf = proba.max(1)
        y_te = te["category"]
        auto = conf >= REVIEW_THRESHOLD
        labels = sorted(df["category"].unique())
        cal, ece = calibration_table(y_te.to_numpy(), pred, conf)
        self.metrics = {
            "ece": ece, "calibration": cal.to_dict("records"),
            "accuracy": float(accuracy_score(y_te, pred)),
            "macro_f1": float(f1_score(y_te, pred, average="macro")),
            "auto_accept_coverage": float(auto.mean()),
            "auto_accept_accuracy": float(accuracy_score(y_te[auto], pred[auto])) if auto.any() else float("nan"),
            "review_queue_rate": float(1 - auto.mean()),
            "n_test": int(len(y_te)),
            "report": classification_report(y_te, pred, output_dict=True, zero_division=0),
            "labels": labels,
            "confusion": confusion_matrix(y_te, pred, labels=labels).tolist(),
        }
        return self.metrics

    def stress_test(self, df: pd.DataFrame, n_splits: int = 5) -> dict:
        """Harder, more honest test: every test merchant is *unseen* during training (GroupKFold by merchant).
        Mirrors the real situation of a brand-new shop appearing on a statement."""
        groups = df["description"].map(merchant_key).to_numpy()
        X = np.array(_prep(df["description"], _amounts(df)), dtype=object)
        y = df["category"].to_numpy()
        n_splits = max(2, min(n_splits, len(set(groups))))
        true, pred, conf = [], [], []
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            if len(set(y[tr])) < 2:
                continue
            model = _pipeline(self.model_name).fit(list(X[tr]), y[tr])
            proba = model.predict_proba(list(X[te]))
            pred.extend(model.classes_[proba.argmax(1)]); conf.extend(proba.max(1)); true.extend(y[te])
        true, pred, conf = np.array(true), np.array(pred), np.array(conf)
        auto = conf >= REVIEW_THRESHOLD
        table, ece = calibration_table(true, pred, conf)
        self.stress = {
            "accuracy": float(accuracy_score(true, pred)),
            "auto_accept_coverage": float(auto.mean()),
            "auto_accept_accuracy": float(accuracy_score(true[auto], pred[auto])) if auto.any() else float("nan"),
            "review_queue_rate": float(1 - auto.mean()),
            "ece": ece, "calibration": table.to_dict("records"), "n": int(len(true)),
            "n_merchants": int(len(set(groups))),
        }
        return self.stress

    # -------------------------------------------------------------- persistence
    def save(self, path=MODEL_PATH) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH) -> "TransactionCategorizer":
        return joblib.load(path)
