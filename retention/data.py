"""Download, clean and store the UCI Online Retail II data.

Run: python -m retention.data
"""
import io
import json
import sqlite3
import urllib.request
import zipfile

import pandas as pd

from retention.config import DB_PATH, RAW_ZIP, REPORTS

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

# Codes that are fees, adjustments, vouchers or tests rather than products.
NON_PRODUCT = (
    r"^(?:POST|DOT|M|C2|C3|D|S|B|BANK CHARGES|ADJUST\d*|AMAZONFEE|PADS|CRUK"
    r"|TEST\d+|GIFT.*)$"
)


def download() -> None:
    if RAW_ZIP.exists():
        return
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    partial = RAW_ZIP.with_suffix(".part")
    urllib.request.urlretrieve(URL, partial)
    partial.rename(RAW_ZIP)


def read_raw() -> pd.DataFrame:
    """Read both yearly sheets into one table."""
    with zipfile.ZipFile(RAW_ZIP) as z:
        workbook = io.BytesIO(z.read("online_retail_II.xlsx"))
    sheets = pd.read_excel(
        workbook, sheet_name=None, engine="calamine", dtype={"Invoice": str, "StockCode": str}
    )
    return pd.concat(sheets.values(), ignore_index=True)


def match_cancellations(sales: pd.DataFrame, credits: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Match each credit to the latest earlier sale line with the same keys.

    Returns the cancellation time per sale line (NaT if none). The time is kept, instead
    of deleting the sale, because on a given cutoff date we may only know about
    cancellations made before that date.
    """
    left = credits[keys + ["invoice_date"]].sort_values("invoice_date")
    right = sales[keys + ["invoice_date"]].assign(sale_row=sales.index).sort_values("invoice_date")
    matched = pd.merge_asof(left, right, on="invoice_date", by=keys)
    matched = matched.dropna(subset="sale_row").drop_duplicates("sale_row")
    return matched.set_index("sale_row")["invoice_date"].reindex(sales.index)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Apply the cleaning rules in order. Returns sales, returns and the rule log."""
    df = raw.set_axis(
        ["invoice", "stock_code", "description", "quantity", "invoice_date", "price",
         "customer_id", "country"], axis=1,
    )
    df["stock_code"] = df["stock_code"].str.strip().str.upper()
    log = [{"rule": "raw rows", "removed": 0, "rows_left": len(df), "why": "As published by UCI"}]

    def drop(mask: pd.Series, rule: str, why: str) -> None:
        nonlocal df
        df = df[~mask]
        log.append({"rule": rule, "removed": int(mask.sum()), "rows_left": len(df), "why": why})

    drop(df.duplicated(), "exact duplicates",
         "Identical in every column. Most come from 1-9 Dec 2010, which is in both yearly sheets")
    drop(df["customer_id"].isna(), "missing customer ID",
         "Cannot be linked to a customer, so cannot be used for retention")
    df = df.astype({"customer_id": "int64"})
    df["amount"] = (df["quantity"] * df["price"]).round(2)
    # Staff sometimes reverse a wrong sale with a "Manual" credit of the same amount.
    manual_credits = df[(df["stock_code"] == "M") & (df["amount"] < 0)]
    drop(df["stock_code"].str.match(NON_PRODUCT), "non-product codes",
         "Postage, fees, manual adjustments, vouchers and test items are not purchases")
    drop(df["price"] <= 0, "zero or negative price", "Free items and corrections, not sales")

    is_return = df["invoice"].str.startswith("C") | (df["quantity"] <= 0)
    returns = df[is_return].reset_index(drop=True)
    drop(is_return, "cancellations and returns", "Moved to the returns table, not deleted")

    sales = df.reset_index(drop=True)
    by_line = match_cancellations(
        sales, returns.assign(quantity=-returns["quantity"]),
        ["customer_id", "stock_code", "price", "quantity"],
    )
    by_amount = match_cancellations(
        sales, manual_credits.assign(amount=-manual_credits["amount"]), ["customer_id", "amount"]
    )
    sales["cancelled_at"] = by_line.fillna(by_amount)
    return sales, returns, log


def save(sales: pd.DataFrame, returns: pd.DataFrame) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        sales.to_sql("sales", con, if_exists="replace", index=False, chunksize=50_000)
        returns.to_sql("returns", con, if_exists="replace", index=False, chunksize=50_000)
        con.execute("CREATE INDEX ix_sales_customer ON sales (customer_id, invoice_date)")
    con.close()


def load_sales() -> pd.DataFrame:
    con = sqlite3.connect(DB_PATH)
    try:
        return pd.read_sql("SELECT * FROM sales", con, parse_dates=["invoice_date", "cancelled_at"])
    finally:
        con.close()


def main() -> None:
    download()
    raw = read_raw()
    sales, returns, log = clean(raw)
    save(sales, returns)

    cancelled = sales["cancelled_at"].notna()
    report = {
        "rules": log,
        "sales_rows": len(sales),
        "return_rows": len(returns),
        "customers": int(sales["customer_id"].nunique()),
        "sales_lines_fully_cancelled_later": int(cancelled.sum()),
        "sales_amount": round(float(sales["amount"].sum()), 2),
        "amount_fully_cancelled_later": round(float(sales.loc[cancelled, "amount"].sum()), 2),
        "returns_amount": round(float(returns["amount"].sum()), 2),
        "first_sale": str(sales["invoice_date"].min()),
        "last_sale": str(sales["invoice_date"].max()),
        "incomplete_month": "2011-12 stops on 9 Dec: kept in the data, excluded from monthly trends",
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "cleaning.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
