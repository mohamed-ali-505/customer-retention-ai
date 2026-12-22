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

# Every cutoff starts a 90-day outcome window. The windows do not overlap, and the last
# training window ends exactly where the test window starts.
TRAIN_CUTOFFS = ["2010-06-17", "2010-09-15", "2010-12-14", "2011-03-14"]
VALIDATION_CUTOFF = "2011-06-12"
TEST_CUTOFF = "2011-09-10"  # window ends 2011-12-09 00:00, the last full 90 days of data

TOP_SHARE = 0.20  # share of customers that can be contacted
WEEKLY_LIST_SIZE = 50
