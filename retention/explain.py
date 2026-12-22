"""Explain a prediction in plain language.

For each aspect of a customer we ask: if this customer were typical in this one aspect,
how much would the chance of buying change?

Features that depend on each other must move together, or the "what if" customer is
impossible. Example: spend = orders x average order value, so changing the number of
orders must also change the spend.
"""
import pandas as pd

MIN_POINTS = 2  # smaller effects are noise to a salesperson
ORDERS = ["orders", "orders_90d", "orders_365d"]
SPEND = ["spend", "spend_90d", "spend_365d"]
TIMING = ["recency_days", "tenure_days", "avg_gap_days", "gap_ratio"]


def make_typical(x: pd.DataFrame, typical: pd.Series, aspect: str) -> pd.DataFrame:
    """Copy of x where one aspect is replaced by the typical (median) customer."""
    x = x.copy()
    if aspect == "timing":
        x[TIMING] = typical[TIMING].to_numpy()
    elif aspect == "order count":
        x[ORDERS] = typical[ORDERS].to_numpy()
        for spend, orders in zip(SPEND, ORDERS, strict=True):
            x[spend] = x[orders] * x["avg_order_value"]
    elif aspect == "order size":
        ratio = typical["avg_order_value"] / x["avg_order_value"]
        x[SPEND] = x[SPEND].mul(ratio, axis=0)
        x["avg_order_value"] = typical["avg_order_value"]
    elif aspect == "product range":
        x["products"] = typical["products"]
    elif aspect == "cancellations":
        x["cancelled_lines"] = typical["cancelled_lines"]
    return x


def describe(aspect: str, c: pd.Series, t: pd.Series) -> str:
    """c is the customer, t is the typical customer."""
    rhythm = f"usual gap {c.avg_gap_days:.0f} days" if c.orders > 1 else "only one order so far"
    return {
        "timing": f"Last order {c.recency_days:.0f} days ago, {rhythm} "
                  f"(typical last order: {t.recency_days:.0f} days ago)",
        "order count": f"Orders in 90 days / year / total: {c.orders_90d:.0f} / {c.orders_365d:.0f}"
                       f" / {c.orders:.0f} (typical: {t.orders_90d:.0f} / {t.orders_365d:.0f}"
                       f" / {t.orders:.0f})",
        "order size": f"Average order GBP {c.avg_order_value:,.0f} (typical: {t.avg_order_value:,.0f})",
        "product range": f"Different products bought: {c.products:.0f} (typical: {t.products:.0f})",
        "cancellations": f"Cancelled order lines: {c.cancelled_lines:.0f} "
                         f"(typical: {t.cancelled_lines:.0f})",
    }[aspect]


ASPECTS = ["timing", "order count", "order size", "product range", "cancellations"]


def explain(features: pd.DataFrame, model: dict) -> pd.Series:
    """For each customer, a list of reasons, strongest first."""
    typical = model["typical_customer"]
    x = features[typical.index]
    chance = model["purchase"].predict_proba
    base = chance(x)[:, 1]
    effects = pd.DataFrame(
        {a: (base - chance(make_typical(x, typical, a))[:, 1]) * 100 for a in ASPECTS}, index=x.index
    )

    def reasons(customer_id: int) -> list[dict]:
        row = effects.loc[customer_id]
        return [
            {
                "aspect": aspect,
                "reason": describe(aspect, x.loc[customer_id], typical),
                "effect": "raises" if row[aspect] > 0 else "lowers",
                "points": round(abs(float(row[aspect])), 1),
            }
            for aspect in row.abs().sort_values(ascending=False).index
            if abs(row[aspect]) >= MIN_POINTS
        ]

    return pd.Series({cid: reasons(cid) for cid in x.index}, dtype=object)


def as_text(reasons: list[dict]) -> str:
    if not reasons:
        return "Close to a typical customer in every aspect"
    return "; ".join(f"{r['reason']}: {r['effect']} the chance by {r['points']} points" for r in reasons)
