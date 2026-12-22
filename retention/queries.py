"""Run the business queries in sql/. Run all of them: python -m retention.queries"""
import sqlite3

import pandas as pd

from retention.config import DB_PATH, REPORTS, SQL


def run_query(name: str) -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql((SQL / f"{name}.sql").read_text(), con)
    finally:
        con.close()


def main() -> None:
    out = REPORTS / "sql"
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(SQL.glob("*.sql")):
        result = run_query(path.stem)
        result.to_csv(out / f"{path.stem}.csv", index=False)
        print(f"\n{path.stem}\n{result.head(12).to_string(index=False)}")


if __name__ == "__main__":
    main()
