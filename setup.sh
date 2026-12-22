#!/usr/bin/env bash
# One command from a fresh clone to a working project: ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

for candidate in "${PYTHON:-}" python3.13 python3.12 python3.14; do
  if [ -n "$candidate" ] && command -v "$candidate" >/dev/null; then PY=$candidate; break; fi
done
[ -n "${PY:-}" ] || { echo "Python 3.12, 3.13 or 3.14 is required"; exit 1; }

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"  # keep the computer usable while training
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --disable-pip-version-check -r requirements-dev.txt
[ -f .env ] || cp .env.example .env

.venv/bin/python -m retention.data        # download, clean, load into SQLite
.venv/bin/python -m retention.queries     # SQL results
.venv/bin/python -m retention.train       # compare models, choose, fit
.venv/bin/python -m retention.final_test  # final 90-day test
.venv/bin/python -m retention.weekly      # this week's list and summary

echo
echo "Ready."
echo "App:   .venv/bin/streamlit run app/streamlit_app.py"
echo "API:   .venv/bin/uvicorn api.main:app"
echo "Tests: .venv/bin/pytest"
