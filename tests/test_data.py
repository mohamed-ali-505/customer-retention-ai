import pandas as pd

from retention.data import clean
from retention.sample import COLUMNS


def raw(*rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def line(invoice="1", code="20001", quantity=2, date="2011-01-01", price=5.0, customer=1):
    return [invoice, code, "ITEM", quantity, pd.Timestamp(date), price, customer, "UK"]


def test_each_rule_removes_its_rows():
    sales, returns, log = clean(raw(
        line(),
        line(),                                  # duplicate
        line(invoice="2", customer=None),        # no customer
        line(invoice="3", code="POST"),          # postage
        line(invoice="4", price=0.0),            # free
        line(invoice="C5", code="20009", quantity=-1),  # return without a matching sale
    ))
    assert [step["removed"] for step in log] == [0, 1, 1, 1, 1, 1]
    assert len(sales) == 1
    assert len(returns) == 1
    assert sales["amount"].item() == 10.0


def test_full_cancellation_keeps_the_sale_and_its_cancellation_time():
    sales, _, _ = clean(raw(
        line(date="2011-01-01"),
        line(invoice="2", date="2011-01-05"),
        line(invoice="C3", quantity=-2, date="2011-01-09"),
    ))
    # Only the latest matching sale is marked.
    assert sales["cancelled_at"].isna().tolist() == [True, False]
    assert sales["cancelled_at"].iloc[1] == pd.Timestamp("2011-01-09")


def test_partial_return_does_not_cancel_the_sale():
    sales, _, _ = clean(raw(line(quantity=10), line(invoice="C2", quantity=-3, date="2011-01-03")))
    assert sales["cancelled_at"].isna().all()


def test_manual_credit_of_the_same_amount_cancels_the_sale():
    sales, _, _ = clean(raw(
        line(quantity=60, price=649.5),
        line(invoice="C2", code="M", quantity=-1, price=38970.0, date="2011-01-02"),
    ))
    assert sales["cancelled_at"].notna().all()
