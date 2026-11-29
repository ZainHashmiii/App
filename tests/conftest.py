import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from finance_ai.data_gen import generate_transactions  # noqa: E402

AS_OF = pd.Timestamp("2026-10-22")


@pytest.fixture(scope="session")
def raw():
    return generate_transactions(end=AS_OF.date(), seed=42)


@pytest.fixture(scope="session")
def tx(raw):
    return raw.drop(columns=["injected_anomaly"])
