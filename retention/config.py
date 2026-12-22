"""Paths and dates shared by the whole project."""
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
# DATA_DIR and friends can be redirected, so CI can run on a small fake sample.
DATA = Path(os.getenv("DATA_DIR", ROOT / "data"))
MODELS = Path(os.getenv("MODELS_DIR", ROOT / "models"))
OUTPUTS = Path(os.getenv("OUTPUTS_DIR", ROOT / "outputs"))
REPORTS = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
SQL = ROOT / "sql"

RAW_ZIP = DATA / "raw" / "online_retail_ii.zip"
DB_PATH = DATA / "retail.db"

WINDOW_DAYS = 90
SEED = 42
