"""Customer features at a cutoff date, and what happened in the 90 days after it.

The one rule that prevents leakage: everything goes through known_sales(), which returns
only the sales lines that were known on a given date.
"""
import numpy as np
import pandas as pd

from retention.config import WINDOW_DAYS

FEATURES = [
    "recency_days", "tenure_days", "orders", "orders_90d", "orders_365d",
    "spend", "spend_90d", "spend_365d", "avg_order_value", "avg_gap_days",
    "gap_ratio", "products", "cancelled_lines",
]


def known_sales(sales: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Sales made before `date` that were not yet fully cancelled on that date."""
    before = sales["invoice_date"] < date
    still_valid = sales["cancelled_at"].isna() | (sales["cancelled_at"] >= date)
    return sales[before & still_valid]


def build_features(sales: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One row per customer with at least one valid purchase before the cutoff."""
    past = known_sales(sales, cutoff)
    orders = past.groupby(["customer_id", "invoice"], as_index=False).agg(
        date=("invoice_date", "min"), amount=("amount", "sum")
    )
    age = (cutoff - orders["date"]).dt.days
    by_customer = orders.groupby("customer_id")

    f = by_customer.agg(
        first=("date", "min"), last=("date", "max"), orders=("invoice", "size"), spend=("amount", "sum")
    )
    f["recency_days"] = (cutoff - f["last"]).dt.days
    f["tenure_days"] = (cutoff - f["first"]).dt.days
    for days in (90, 365):
        recent = orders[age < days].groupby("customer_id")["amount"].agg(["size", "sum"])
        f[f"orders_{days}d"] = recent["size"].reindex(f.index, fill_value=0)
        f[f"spend_{days}d"] = recent["sum"].reindex(f.index, fill_value=0.0)
    f["avg_order_value"] = f["spend"] / f["orders"]
    # One-time buyers have no gap between orders, so their full tenure is used instead.
    gaps = (f["last"] - f["first"]).dt.days / (f["orders"] - 1).replace(0, np.nan)
    f["avg_gap_days"] = gaps.fillna(f["tenure_days"]).clip(lower=1)
    f["gap_ratio"] = f["recency_days"] / f["avg_gap_days"]
    f["products"] = past.groupby("customer_id")["stock_code"].nunique()
    cancelled = sales[sales["cancelled_at"] < cutoff].groupby("customer_id").size()
    f["cancelled_lines"] = cancelled.reindex(f.index, fill_value=0)
    return f[FEATURES].astype(float)


def build_outcomes(sales: pd.DataFrame, cutoff: pd.Timestamp, customers: pd.Index) -> pd.DataFrame:
    """What each customer bought in the window [cutoff, cutoff + 90 days)."""
    end = cutoff + pd.Timedelta(days=WINDOW_DAYS)
    window = known_sales(sales, end)
    window = window[window["invoice_date"] >= cutoff]
    spend = window.groupby("customer_id")["amount"].sum().reindex(customers, fill_value=0.0)
    return pd.DataFrame({"bought": (spend > 0).astype(int), "future_spend": spend})
