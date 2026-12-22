"""Create a small FAKE dataset with the same problems as the real one.

Used by the tests, by GitHub Actions, and for a quick try without the download.
Results from this data mean nothing. Run: python -m retention.sample
"""
import numpy as np
import pandas as pd

from retention.config import SEED
from retention.data import clean, save

COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country",
]


def fake_raw(customers: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    start, end = pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09")
    rows, invoice = [], 100000
    for customer_id in range(10000, 10000 + customers):
        gap = rng.lognormal(4, 0.8)  # usual days between orders
        size = rng.lognormal(1.5, 0.8)
        date = start + pd.Timedelta(days=float(rng.uniform(0, 600)))
        while date < end:
            invoice += 1
            when = date.floor("min") + pd.Timedelta(hours=10)
            for _ in range(rng.integers(1, 5)):
                code = str(rng.integers(20000, 20050))
                price = round(float(rng.uniform(1, 9)), 2)
                quantity = int(1 + rng.poisson(size))
                line = [str(invoice), code, "FAKE ITEM", quantity, when, price, customer_id, "United Kingdom"]
                rows.append(line)
                if rng.random() < 0.03:
                    cancel = line.copy()
                    cancel[0], cancel[3] = f"C{invoice}", -quantity
                    cancel[4] = when + pd.Timedelta(days=int(rng.integers(1, 40)))
                    rows.append(cancel)
            if rng.random() < 0.10:
                rows.append([str(invoice), "POST", "POSTAGE", 1, when, 18.0, customer_id, "United Kingdom"])
            if rng.random() < 0.15:  # stops buying
                break
            date += pd.Timedelta(days=float(rng.exponential(gap)) + 1)
    raw = pd.DataFrame(rows, columns=COLUMNS)
    anonymous = raw.sample(frac=0.05, random_state=SEED).assign(**{"Customer ID": np.nan})
    return pd.concat([raw, anonymous, raw.head(50)], ignore_index=True)


if __name__ == "__main__":
    sales, returns, _ = clean(fake_raw())
    save(sales, returns)
    print(f"Saved a FAKE sample: {len(sales)} sale lines, {sales['customer_id'].nunique()} customers")
