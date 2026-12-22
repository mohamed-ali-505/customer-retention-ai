"""Proof that features at a cutoff never use anything that happened later."""
import pandas as pd
import pytest

from retention import config
from retention.features import build_features, build_outcomes

CUTOFF = pd.Timestamp("2011-03-14")


def test_changing_the_future_does_not_change_the_features(sales):
    before = build_features(sales, CUTOFF)
    changed = sales.copy()
    future = changed["invoice_date"] >= CUTOFF
    assert future.any()
    changed.loc[future, "amount"] = 1_000_000.0
    changed.loc[future, "stock_code"] = "99999"
    # Every old sale that is still valid gets cancelled after the cutoff.
    old_and_valid = ~future & changed["cancelled_at"].isna()
    changed.loc[old_and_valid, "cancelled_at"] = CUTOFF + pd.Timedelta(days=1)
    pd.testing.assert_frame_equal(before, build_features(changed, CUTOFF))


def test_deleting_the_future_does_not_change_the_features(sales):
    known = sales[sales["invoice_date"] < CUTOFF].copy()
    known.loc[known["cancelled_at"] >= CUTOFF, "cancelled_at"] = pd.NaT
    pd.testing.assert_frame_equal(build_features(sales, CUTOFF), build_features(known, CUTOFF))


def test_the_check_can_fail(sales):
    """Changing the past must change the features, or the tests above prove nothing."""
    changed = sales.copy()
    changed.loc[changed["invoice_date"] < CUTOFF, "amount"] += 1
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(build_features(sales, CUTOFF), build_features(changed, CUTOFF))


def test_a_sale_exactly_at_the_cutoff_belongs_to_the_outcome():
    sale = pd.DataFrame({
        "invoice": ["1", "2"], "customer_id": [1, 1], "stock_code": ["A", "A"], "amount": [10.0, 20.0],
        "invoice_date": [CUTOFF - pd.Timedelta(days=5), CUTOFF], "cancelled_at": pd.NaT,
    })
    features = build_features(sale, CUTOFF)
    assert features.loc[1, "spend"] == 10.0
    assert build_outcomes(sale, CUTOFF, features.index).loc[1, "future_spend"] == 20.0


def test_no_outcome_window_overlaps_a_later_cutoff():
    cutoffs = [*config.TRAIN_CUTOFFS, config.VALIDATION_CUTOFF, config.TEST_CUTOFF]
    dates = [pd.Timestamp(c) for c in cutoffs]
    window = pd.Timedelta(days=config.WINDOW_DAYS)
    for earlier, later in zip(dates, dates[1:], strict=False):
        assert earlier + window <= later
