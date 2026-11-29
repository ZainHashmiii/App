"""Per-user storage, model and analytics caching."""
from __future__ import annotations

import os
import shutil
import threading
import warnings
from pathlib import Path

import pandas as pd

from finance_ai import anomaly as A
from finance_ai import db
from finance_ai import forecast as F
from finance_ai import pipeline
from finance_ai.categorizer import TransactionCategorizer
from finance_ai.config import SEED_MODEL


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self._lock = threading.RLock()
        self._an: dict = {}
        self._models: dict = {}

    # ---- paths
    def user_dir(self, uid: int) -> Path:
        return self.data_dir / "users" / str(int(uid))

    def db_path(self, uid: int) -> Path:
        return self.user_dir(uid) / "finance.db"

    def model_path(self, uid: int) -> Path:
        return self.user_dir(uid) / "categorizer.joblib"

    @property
    def base_model_path(self) -> Path:
        return self.data_dir / "base_model.joblib"

    # ---- setup
    def ensure_base_model(self) -> None:
        """Train the shared starter model once (about 10 s on first launch)."""
        if self.base_model_path.exists():
            return
        if SEED_MODEL.exists():                      # fast path: copy the shipped starter model
            try:
                TransactionCategorizer.load(SEED_MODEL)   # make sure it loads with the installed library versions
                shutil.copy(SEED_MODEL, self.base_model_path)
                return
            except Exception:
                pass                                  # incompatible or corrupt -> train a fresh one below
        base = pipeline.base_training()
        model = TransactionCategorizer().fit(base, select_best=True)
        model.evaluate_holdout(base)
        model.stress_test(base)
        tmp = self.base_model_path.with_suffix(f".{os.getpid()}.tmp")
        model.save(tmp)
        os.replace(tmp, self.base_model_path)             # atomic: other workers never see a half-written file

    def ensure_user(self, uid: int) -> None:
        self.user_dir(uid).mkdir(parents=True, exist_ok=True)
        db.init_db(self.db_path(uid))
        if not self.model_path(uid).exists():
            shutil.copy(self.base_model_path, self.model_path(uid))

    def base_stress(self) -> dict:
        return self.base_model().stress

    def base_model(self) -> TransactionCategorizer:
        return self._load(self.base_model_path)

    # ---- models
    def _load(self, path: Path) -> TransactionCategorizer:
        key = (str(path), path.stat().st_mtime_ns)
        with self._lock:
            hit = self._models.get(str(path))
            if hit and hit[0] == key:
                return hit[1]
            model = TransactionCategorizer.load(path)
            self._models[str(path)] = (key, model)
            return model

    def model(self, uid: int) -> TransactionCategorizer:
        self.ensure_user(uid)
        return self._load(self.model_path(uid))

    def retrain(self, uid: int, full: bool = False) -> TransactionCategorizer:
        self.ensure_user(uid)
        with self._lock:
            m = pipeline.retrain(self.db_path(uid), self.model_path(uid), select_best=full, stress=False,
                                 extra=pipeline.base_training(), stress_from=self.base_stress())
            return m

    # ---- analytics (cached until the user's database changes)
    def analytics(self, uid: int):
        self.ensure_user(uid)
        dbp = self.db_path(uid)
        st = dbp.stat()
        key = (st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._an.get(uid)
            if hit and hit[0] == key:
                return hit[1]
            df = db.load_transactions(dbp)
            if df.empty:
                result = None
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    det = A.detect(df)
                    clean = A.clean_history(det)
                    as_of = df["date"].max()
                    try:
                        fc, board, best = F.forecast(clean, horizon=3, as_of=as_of)
                        err = None
                    except ValueError as exc:
                        fc, board, best, err = None, None, None, str(exc)
                result = {"df": df, "det": det, "clean": clean, "as_of": as_of, "fc": fc, "board": board,
                          "best": best, "forecast_error": err}
            if len(self._an) > 40:
                self._an.pop(next(iter(self._an)))
            self._an[uid] = (key, result)
            return result

    def clear_user_data(self, uid: int) -> None:
        with self._lock:
            db.reset(self.db_path(uid))
            self._an.pop(uid, None)
