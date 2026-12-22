"""Simple RFM segments: recency, frequency and money, with fixed rules anyone can check."""
import numpy as np
import pandas as pd

SEGMENTS = {
    "Champions": "Ordered in the last 90 days, 5+ orders, top 20% by total spend",
    "Active repeat": "Ordered in the last 90 days, 2+ orders, not a champion",
    "New": "First and only order in the last 90 days",
    "Slipping": "2+ orders, last one 90 to 180 days ago",
    "Lapsed repeat": "2+ orders, nothing for 180 days or more",
    "Lapsed one-time": "One order, 90 days ago or more",
}


def assign_segments(features: pd.DataFrame) -> pd.Series:
    recency, orders, spend = features["recency_days"], features["orders"], features["spend"]
    recent = recency < 90
    big = spend >= spend.quantile(0.80)
    return pd.Series(
        np.select(
            [
                recent & (orders >= 5) & big,
                recent & (orders >= 2),
                recent,
                (orders >= 2) & (recency < 180),
                orders >= 2,
            ],
            list(SEGMENTS)[:5],
            default="Lapsed one-time",
        ),
        index=features.index, name="segment",
    )
