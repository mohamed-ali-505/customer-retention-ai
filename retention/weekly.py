"""The weekly run: contact list, summary, and a record that stops double sending.

Prepare a week without sending it: python -m retention.weekly [--date 2011-12-10] [--language ar]
"""
import argparse
import json
import logging
import sqlite3
from contextlib import closing

import pandas as pd

from retention import service
from retention.config import OUTPUTS
from retention.summary import weekly_facts, write_summary


def week_id(as_of: pd.Timestamp) -> str:
    year, week, _ = as_of.isocalendar()
    return f"{year}-W{week:02d}"


def saved(as_of: pd.Timestamp, language: str) -> dict | None:
    path = OUTPUTS / "weeks" / f"{week_id(as_of)}_{language}.json"
    return json.loads(path.read_text()) if path.exists() else None


def prepare(as_of: pd.Timestamp, language: str = "en", refresh: bool = False) -> dict:
    """Build the list and the summary for a week, or return the saved ones.

    The saved file is why a model is called only once per week, even if the run repeats.
    """
    existing = saved(as_of, language)
    if existing and not refresh:
        return existing
    contacts = service.priority_rows(as_of)
    facts = weekly_facts(service.scored(as_of), contacts, as_of)
    result = {
        "week": week_id(as_of),
        "date": str(as_of.date()),
        "facts": facts,
        "summary": write_summary(facts, language),
        "contacts": json.loads(contacts.to_json(orient="records")),
    }
    path = OUTPUTS / "weeks" / f"{result['week']}_{language}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _db() -> sqlite3.Connection:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(OUTPUTS / "sends.db")
    con.execute("CREATE TABLE IF NOT EXISTS sends (week TEXT PRIMARY KEY, status TEXT, updated_at TEXT)")
    return con


def claim(week: str) -> bool:
    """Reserve a week for sending. Only the first caller gets True.

    The week is claimed BEFORE sending. If the run crashes in between, the week stays
    claimed and a person has to check it. We prefer a missed list to a double one.
    """
    with closing(_db()) as con, con:
        cursor = con.execute(
            "INSERT OR IGNORE INTO sends VALUES (?, 'claimed', datetime('now'))", (week,)
        )
        return cursor.rowcount == 1


def mark_sent(week: str) -> bool:
    with closing(_db()) as con, con:
        cursor = con.execute(
            "UPDATE sends SET status = 'sent', updated_at = datetime('now')"
            " WHERE week = ? AND status = 'claimed'", (week,)
        )
        return cursor.rowcount == 1


def status(week: str) -> str:
    with closing(_db()) as con:
        row = con.execute("SELECT status FROM sends WHERE week = ?", (week,)).fetchone()
    return row[0] if row else "not sent"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=pd.Timestamp, help="default: the newest date in the data")
    parser.add_argument("--language", choices=["en", "ar"], default="en")
    parser.add_argument("--refresh", action="store_true", help="write the summary again (new model call)")
    args = parser.parse_args()
    result = prepare(args.date or service.latest_date(), args.language, args.refresh)
    summary = result["summary"]
    print(f"Week {result['week']}: {len(result['contacts'])} customers, summary by {summary['source']}"
          f" ({summary['model'] or 'no model'})")
    if summary["note"]:
        print(f"Note: {summary['note']}")
    print(summary["text"])


if __name__ == "__main__":
    main()
