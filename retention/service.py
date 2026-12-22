"""Everything the app, the API and the weekly run have in common."""
from functools import lru_cache

import pandas as pd

from retention.config import WEEKLY_LIST_SIZE
from retention.data import load_sales
from retention.explain import as_text, explain
from retention.features import known_sales
from retention.model import load_model
from retention.priority import contact_list, score_customers
from retention.segments import SEGMENTS

sales = lru_cache(maxsize=1)(load_sales)
model = lru_cache(maxsize=1)(load_model)


def latest_date() -> pd.Timestamp:
    """The day after the last sale: the newest date we can score."""
    return sales()["invoice_date"].max().normalize() + pd.Timedelta(days=1)


@lru_cache(maxsize=8)
def scored(as_of: pd.Timestamp) -> pd.DataFrame:
    if as_of > latest_date():
        raise ValueError(f"No data after {latest_date().date()}")
    return score_customers(sales(), as_of, model())


def overview(as_of: pd.Timestamp) -> dict:
    s = scored(as_of)
    group = s[s["priority_group"]]
    return {
        "date": str(as_of.date()),
        "customers": len(s),
        "bought_in_last_90_days": int((s["recency_days"] < 90).sum()),
        "average_buy_probability": round(float(s["buy_probability"].mean()), 4),
        "expected_spend_90d": round(float(s["expected_spend"].sum()), 2),
        "priority_group_customers": len(group),
        "priority_group_expected_spend": round(float(group["expected_spend"].sum()), 2),
    }


def segment_table(as_of: pd.Timestamp) -> pd.DataFrame:
    table = scored(as_of).groupby("segment").agg(
        customers=("orders", "size"),
        past_year_spend=("spend_365d", "sum"),
        buy_probability=("buy_probability", "mean"),
        expected_spend=("expected_spend", "sum"),
        in_priority_group=("priority_group", "sum"),
    )
    table = table.reindex([s for s in SEGMENTS if s in table.index]).round(4)
    table["rule"] = [SEGMENTS[s] for s in table.index]
    return table.reset_index()


def priority_rows(as_of: pd.Timestamp, size: int = WEEKLY_LIST_SIZE) -> pd.DataFrame:
    contacts = contact_list(scored(as_of), size)
    reasons = explain(contacts, model())
    country = sales().groupby("customer_id")["country"].last()
    return pd.DataFrame({
        "rank": contacts["rank"],
        "customer_id": contacts.index,
        "country": country.reindex(contacts.index),
        "segment": contacts["segment"],
        "risk_level": contacts["risk_level"],
        "buy_probability": contacts["buy_probability"].round(3),
        "spend_if_buys": contacts["spend_if_buys"].round(0),
        "expected_spend": contacts["expected_spend"].round(0),
        "spend_at_risk": contacts["spend_at_risk"].round(0),
        "days_since_last_order": contacts["recency_days"].astype(int),
        "reasons": [as_text(r) for r in reasons],
    }).reset_index(drop=True)


def customer(customer_id: int, as_of: pd.Timestamp) -> dict | None:
    s = scored(as_of)
    if customer_id not in s.index:
        return None
    row = s.loc[[customer_id]]
    c = row.iloc[0]
    history = known_sales(sales(), as_of)
    history = history[history["customer_id"] == customer_id]
    monthly = history.groupby(history["invoice_date"].dt.strftime("%Y-%m"))["amount"].sum()
    return {
        "customer_id": customer_id,
        "country": history["country"].iloc[-1],
        "segment": c["segment"],
        "buy_probability": round(float(c["buy_probability"]), 3),
        "risk_level": c["risk_level"],
        "spend_if_buys": round(float(c["spend_if_buys"]), 2),
        "expected_spend": round(float(c["expected_spend"]), 2),
        "in_priority_group": bool(c["priority_group"]),
        "days_since_last_order": int(c["recency_days"]),
        "orders": int(c["orders"]),
        "total_spend": round(float(c["spend"]), 2),
        "reasons": explain(row, model()).iloc[0],
        "monthly_spend": monthly.round(2).to_dict(),
    }
