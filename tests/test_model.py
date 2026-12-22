import numpy as np
import pandas as pd
import pytest

from retention import service
from retention.explain import make_typical
from retention.model import revenue_coverage
from retention.priority import contact_list, score_customers
from retention.train import choose


def test_revenue_coverage():
    actual = np.array([100, 0, 0, 0, 0])
    assert revenue_coverage(actual, np.array([9, 1, 1, 1, 1]), share=0.2) == 1.0
    assert revenue_coverage(actual, np.array([0, 1, 1, 1, 1]), share=0.2) == 0.0


def test_the_simplest_model_wins_when_the_gain_is_small():
    scores = {"simple": {"pr_auc": 0.700}, "complex": {"pr_auc": 0.705}}
    assert choose(scores) == "simple"
    scores["complex"]["pr_auc"] = 0.75
    assert choose(scores) == "complex"


def test_priority_uses_value_then_risk(trained):
    scored = service.scored(service.latest_date())
    group = scored[scored["priority_group"]]
    assert len(group) == int(len(scored) * 0.2)
    assert group["expected_spend"].min() >= scored.loc[~scored["priority_group"], "expected_spend"].max()
    assert contact_list(scored, 10)["spend_at_risk"].is_monotonic_decreasing


def test_dates_inside_the_training_period_are_refused(trained, sales):
    with pytest.raises(ValueError, match="use a later date"):
        score_customers(sales, pd.Timestamp("2011-06-01"), service.model())


def test_what_if_customer_stays_possible():
    x = pd.DataFrame({"orders": [4.0], "orders_90d": [2.0], "orders_365d": [4.0], "avg_order_value": [50.0],
                      "spend": [200.0], "spend_90d": [100.0], "spend_365d": [200.0]})
    typical = pd.Series({"orders": 2.0, "orders_90d": 1.0, "orders_365d": 2.0, "avg_order_value": 25.0})
    fewer = make_typical(x, typical, "order count").iloc[0]
    assert fewer["spend"] == fewer["orders"] * fewer["avg_order_value"] == 100.0
    smaller = make_typical(x, typical, "order size").iloc[0]
    assert smaller["spend"] == smaller["orders"] * smaller["avg_order_value"] == 100.0
