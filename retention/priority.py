"""Turn a trained model into a ranked contact list for one date.

Two steps, so that both value and risk count:
1. Value decides who is on the list: the top 20% by expected spend
   (chance of buying x spend if they buy).
2. Risk decides who is called first: inside that group, sort by spend at risk
   (chance of NOT buying x spend if they buy).
"""
import pandas as pd

from retention.config import TOP_SHARE
from retention.features import build_features
from retention.segments import assign_segments


def score_customers(sales: pd.DataFrame, as_of: pd.Timestamp, model: dict) -> pd.DataFrame:
    if as_of < pd.Timestamp(model["valid_from"]):
        raise ValueError(f"The model was trained on data up to {model['valid_from']}; use a later date")
    x = build_features(sales, as_of)
    scored = x.copy()
    scored["segment"] = assign_segments(x)
    scored["buy_probability"] = model["purchase"].predict_proba(x)[:, 1]
    scored["risk"] = 1 - scored["buy_probability"]
    scored["spend_if_buys"] = model["value"].predict(x)
    scored["expected_spend"] = scored["buy_probability"] * scored["spend_if_buys"]
    scored["spend_at_risk"] = scored["risk"] * scored["spend_if_buys"]
    scored["risk_level"] = pd.cut(
        scored["risk"], [0, 0.3, 0.6, 1], labels=["Low", "Medium", "High"], include_lowest=True
    ).astype(str)
    cut = int(len(scored) * TOP_SHARE)
    scored["priority_group"] = scored["expected_spend"].rank(ascending=False, method="first") <= cut
    return scored


def contact_list(scored: pd.DataFrame, size: int) -> pd.DataFrame:
    top = scored[scored["priority_group"]].sort_values("spend_at_risk", ascending=False).head(size)
    return top.assign(rank=range(1, len(top) + 1))
