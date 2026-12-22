"""Streamlit app. Run: streamlit run app/streamlit_app.py"""
import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retention import service, weekly  # noqa: E402
from retention.config import REPORTS  # noqa: E402
from retention.queries import run_query  # noqa: E402
from retention.summary import template, weekly_facts  # noqa: E402

BLUE = "#257de0"
LIST_COLUMNS = {
    "rank": st.column_config.NumberColumn("Call order", width="small"),
    "customer_id": st.column_config.NumberColumn("Customer", format="%d"),
    "country": "Country",
    "segment": "Segment",
    "risk_level": "Risk of not buying",
    "buy_probability": st.column_config.NumberColumn("Chance of buying", format="percent"),
    "spend_if_buys": st.column_config.NumberColumn("Spend if they buy (GBP)", format="localized"),
    "expected_spend": st.column_config.NumberColumn("Expected spend (GBP)", format="localized"),
    "spend_at_risk": st.column_config.NumberColumn("Spend at risk (GBP)", format="localized"),
    "days_since_last_order": st.column_config.NumberColumn("Days since last order"),
    "reasons": st.column_config.TextColumn("Main reasons", width="large"),
}


def overview_page(as_of: pd.Timestamp) -> None:
    st.title("Overview")
    o = service.overview(as_of)
    share = o["priority_group_expected_spend"] / o["expected_spend_90d"]
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{o['customers']:,}")
    b.metric("Bought in the last 90 days", f"{o['bought_in_last_90_days']:,}")
    c.metric("Expected spend, next 90 days", f"£{o['expected_spend_90d']:,.0f}")
    d.metric("Expected from the top 20%", f"{share:.0%}")
    st.caption("Expected spend is a model estimate. On the final test the model's total was too low, "
               "so use it to rank customers, not as a sales forecast.")

    st.subheader("Revenue by month")
    monthly = run_query("01_monthly_revenue")
    monthly = monthly[monthly["month"] < as_of.strftime("%Y-%m")]
    st.altair_chart(
        alt.Chart(monthly).mark_bar(color=BLUE).encode(
            x=alt.X("month:O", title=None),
            y=alt.Y("revenue:Q", title="Revenue (GBP)", axis=alt.Axis(format=",.0f")),
            tooltip=["month", alt.Tooltip("revenue:Q", format=",.0f"), "orders", "customers"],
        ),
        width="stretch",
    )

    results = REPORTS / "final_test.json"
    if results.exists():
        test = json.loads(results.read_text())
        st.subheader("How good is the ranking?")
        st.write(f"Share of real revenue that came from the top 20% of customers, in the 90 days "
                 f"after {test['cutoff']}. The model had not seen this period.")
        coverage = pd.Series(test["revenue_in_top_20pct"], name="share").rename_axis("ranking").reset_index()
        bars = alt.Chart(coverage).encode(
            y=alt.Y("ranking:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("share:Q", title="Share of real revenue", axis=alt.Axis(format=".0%", tickCount=5)),
        )
        st.altair_chart(
            bars.mark_bar(color=BLUE) + bars.mark_text(align="left", dx=4).encode(
                text=alt.Text("share:Q", format=".1%")),
            width="stretch",
        )


def segments_page(as_of: pd.Timestamp) -> None:
    st.title("Segments")
    table = service.segment_table(as_of)
    shares = table[["segment", "customers", "expected_spend"]].rename(
        columns={"customers": "Customers", "expected_spend": "Expected spend"}).set_index("segment")
    long = (shares / shares.sum()).reset_index().melt("segment", var_name="Share of", value_name="share")
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            y=alt.Y("segment:N", sort=list(table["segment"]), title=None),
            yOffset="Share of:N",
            x=alt.X("share:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)),
            color=alt.Color("Share of:N", scale=alt.Scale(range=[BLUE, "#f47230"]),
                            legend=alt.Legend(orient="top")),
            tooltip=["segment", "Share of", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=320),
        width="stretch",
    )
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "segment": "Segment",
        "customers": "Customers",
        "past_year_spend": st.column_config.NumberColumn("Spend in the past year (GBP)", format="localized"),
        "buy_probability": st.column_config.NumberColumn("Average chance of buying", format="percent"),
        "expected_spend": st.column_config.NumberColumn("Expected spend (GBP)", format="localized"),
        "in_priority_group": "In the top 20%",
        "rule": st.column_config.TextColumn("Rule", width="large"),
    })


def customer_page(as_of: pd.Timestamp) -> None:
    st.title("Customer lookup")
    ids = service.scored(as_of).index
    default = int(service.priority_rows(as_of, 1)["customer_id"].iloc[0])
    customer_id = st.number_input("Customer ID", value=default, step=1, format="%d")
    c = service.customer(int(customer_id), as_of)
    if c is None:
        st.warning(f"No purchase by customer {customer_id} before {as_of.date()}. "
                   f"IDs run from {ids.min()} to {ids.max()}.")
        return
    orders = "1 order" if c["orders"] == 1 else f"{c['orders']} orders"
    st.write(f"{c['segment']} customer from {c['country']}. {orders}, "
             f"£{c['total_spend']:,.0f} in total. Last order {c['days_since_last_order']} days ago.")
    a, b, d, e = st.columns(4)
    a.metric("Chance of buying in 90 days", f"{c['buy_probability']:.0%}")
    b.metric("Risk of not buying", c["risk_level"])
    d.metric("Spend if they buy", f"£{c['spend_if_buys']:,.0f}")
    e.metric("In the top 20%", "Yes" if c["in_priority_group"] else "No")

    st.subheader("Why this prediction")
    if not c["reasons"]:
        st.write("This customer is close to a typical customer in every aspect.")
    for r in c["reasons"]:
        verb = "Raises" if r["effect"] == "raises" else "Lowers"
        st.markdown(f"- {r['reason']}. **{verb} the chance by {r['points']:.0f} points.**")
    st.caption("Each effect compares this customer with a typical one in that single aspect. "
               "Effects overlap, so they do not add up to the final chance.")

    st.subheader("Spend by month")
    spend = pd.Series(c["monthly_spend"], name="spend")
    months = pd.period_range(spend.index.min(), as_of - pd.Timedelta(days=1), freq="M").astype(str)
    spend = spend.reindex(months, fill_value=0).rename_axis("month").reset_index()
    st.altair_chart(
        alt.Chart(spend).mark_bar(color=BLUE).encode(
            x=alt.X("month:O", title=None), y=alt.Y("spend:Q", title="Spend (GBP)"),
            tooltip=["month", alt.Tooltip("spend:Q", format=",.0f")],
        ),
        width="stretch",
    )


def priority_page(as_of: pd.Timestamp) -> None:
    st.title("Priority list")
    week = weekly.week_id(as_of)
    rows = service.priority_rows(as_of)
    language = st.segmented_control("Summary language", ["English", "Arabic"], default="English",
                                    required=True)
    code = "ar" if language == "Arabic" else "en"
    run = weekly.saved(as_of, code)
    if run:
        text, info = run["summary"]["text"], run["summary"]
        written_by = f"Written by {info['model']}, numbers checked." if info["source"] == "model" \
            else f"Fixed template. {info['note'] or ''}"
    else:
        text = template(weekly_facts(service.scored(as_of), rows, as_of), code)
        written_by = "Fixed template. The weekly run for this week has not been made yet."
    with st.container(border=True):
        # Escaped because the text may come from a model. The direction keeps mixed Arabic readable.
        st.html(f'<div dir="{"rtl" if code == "ar" else "ltr"}">{html.escape(text)}</div>')
    st.caption(f"Week {week}. Send status: {weekly.status(week)}. {written_by}")

    all_levels = ["High", "Medium", "Low"]
    levels = st.multiselect("Risk of not buying", all_levels, default=all_levels)
    shown = rows[rows["risk_level"].isin(levels)]
    st.dataframe(shown, hide_index=True, width="stretch", height=520, column_config=LIST_COLUMNS)
    st.download_button("Download CSV", shown.to_csv(index=False), f"contacts_{week}.csv", "text/csv")
    st.caption("Who is on the list: the top 20% by expected spend. Who comes first: the most spend at risk. "
               "The list shows who is likely to buy. It does not prove that a call causes a purchase.")


def main() -> None:
    st.set_page_config(page_title="Customer retention", layout="wide")
    pages = {"Overview": overview_page, "Segments": segments_page, "Customer lookup": customer_page,
             "Priority list": priority_page}
    with st.sidebar:
        page = st.radio("Page", list(pages))
        newest = service.latest_date().date()
        first = pd.Timestamp(service.model()["valid_from"]).date()
        picked = st.date_input("Score as of", value=newest, min_value=first, max_value=newest)
        st.caption("UCI Online Retail II, December 2009 to December 2011. "
                   f"Dates before {first} are blocked because the model was trained on them.")
    pages[page](pd.Timestamp(picked))


main()
