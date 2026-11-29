"""Central configuration: paths, currency and category groups."""
from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ON_VERCEL = bool(os.environ.get("VERCEL"))
# Vercel's project folder is read-only; only /tmp is writable (and temporary).
DATA_DIR = Path("/tmp/finsight_data") if ON_VERCEL else ROOT / "data"
SEED_MODEL = ROOT / "seed" / "base_model.joblib"   # pre-trained starter model shipped with the code
REPORT_DIR = ROOT / "reports"
DB_PATH = DATA_DIR / "finance.db"
MODEL_PATH = DATA_DIR / "categorizer.joblib"

CURRENCY = "PKR"

CATEGORIES = [
    "Groceries", "Dining", "Transport", "Utilities", "Mobile & Internet",
    "Shopping", "Entertainment", "Health", "Education", "Rent & Housing",
    "Transfers", "Income",
]

# Budget logic treats these groups differently.
NEEDS = {"Groceries", "Utilities", "Rent & Housing", "Transport",
         "Health", "Education", "Mobile & Internet"}
WANTS = {"Dining", "Shopping", "Entertainment"}

# Predictions below this confidence are routed to the human review queue.
REVIEW_THRESHOLD = 0.60

LABEL_DEMO = "demo"    # bootstrapped labelled history
LABEL_USER = "user"    # manually verified / corrected by the user
LABEL_MODEL = "model"  # predicted by the AI, not yet verified
