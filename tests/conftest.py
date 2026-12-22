"""Tests run on a small fake dataset in a temporary folder, without any key."""
import os
import tempfile
from pathlib import Path

import pytest

# Set before importing the project, because config.py reads these at import time.
_tmp = Path(tempfile.mkdtemp(prefix="retention-tests-"))
for name in ("DATA", "MODELS", "OUTPUTS", "REPORTS"):
    os.environ[f"{name}_DIR"] = str(_tmp / name.lower())
os.environ.update({"GEMINI_API_KEY": "", "GROQ_API_KEY": "", "LLM_PRIMARY": "gemini", "LLM_FALLBACK": "groq"})


@pytest.fixture(scope="session")
def sales():
    from retention import data, sample

    cleaned, returns, _ = data.clean(sample.fake_raw())
    data.save(cleaned, returns)
    return data.load_sales()


@pytest.fixture(scope="session")
def trained(sales):
    from retention import train

    train.main()
