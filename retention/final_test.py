"""Score the already chosen and saved model on the last 90-day window.

Nothing is tuned here: the model comes from models/model.joblib.
Run: python -m retention.final_test
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from retention.config import REPORTS, SEED, TEST_CUTOFF, TOP_SHARE, WEEKLY_LIST_SIZE
from retention.data import load_sales
from retention.features import build_outcomes
from retention.model import (
    load_model,
    own_average,
    revenue_coverage,
    rounded,
    score_probability,
    score_value,
)
from retention.priority import contact_list, score_customers

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#999999", "#444444"


def bootstrap_difference(metric, truth, a, b, repeats: int = 500) -> list[float]:
    """95% interval for metric(a) - metric(b), resampling customers."""
    rng = np.random.default_rng(SEED)
    truth, a, b = np.asarray(truth), np.asarray(a), np.asarray(b)
    diffs = []
    for _ in range(repeats):
        i = rng.integers(0, len(truth), len(truth))
        diffs.append(metric(truth[i], a[i]) - metric(truth[i], b[i]))
    return [float(v) for v in np.percentile(diffs, [2.5, 97.5])]


def calibration_table(bought: pd.Series, p: pd.Series) -> list[dict]:
    """Ten equal groups by predicted chance: predicted versus actual."""
    groups = pd.qcut(p, 10, labels=False, duplicates="drop")
    table = pd.DataFrame({"predicted": p, "actual": bought}).groupby(groups).mean()
    return table.to_dict("records")


def save_figures(table: list[dict], actual: pd.Series, rankings: dict) -> None:
    out = REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "bold",
    })
    t = pd.DataFrame(table) * 100
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1)
    ax.plot(t["predicted"], t["actual"], color=BLUE, marker="o", linewidth=2)
    ax.text(62, 56, "perfect calibration", color=INK, fontsize=9)
    ax.set(title="Calibration on the final test", xlabel="Predicted chance of buying (%)",
           ylabel="Customers who really bought (%)")
    fig.savefig(out / "calibration.png", dpi=130, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    n = len(actual)
    share = np.arange(1, n + 1) / n * 100
    styles = {"Expected spend (model)": (BLUE, "-"), "Past-year spend": (ORANGE, "-"),
              "Recency rule": (INK, ":")}
    for name, (color, line) in styles.items():
        order = np.argsort(-np.asarray(rankings[name]), kind="stable")
        covered = actual.to_numpy()[order].cumsum() / actual.sum() * 100
        ax.plot(share, covered, color=color, linestyle=line, linewidth=2, label=name)
    ax.plot([0, 100], [0, 100], color=GREY, linestyle="--", linewidth=1, label="Random choice")
    ax.axvline(TOP_SHARE * 100, color=GREY, linewidth=0.8)
    ax.set(title="Share of real revenue reached, by share of customers contacted",
           xlabel="Customers contacted (%)", ylabel="Real revenue in the next 90 days (%)")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "revenue_coverage.png", dpi=130, bbox_inches="tight")


def main() -> None:
    sales, model = load_sales(), load_model()
    cutoff = pd.Timestamp(TEST_CUTOFF)
    scored = score_customers(sales, cutoff, model)
    outcome = build_outcomes(sales, cutoff, scored.index)
    bought, actual = outcome["bought"], outcome["future_spend"]
    p = scored["buy_probability"]
    p_rule = model["recency_rule"].predict_proba(scored[model["typical_customer"].index])[:, 1]

    rankings = {
        "Expected spend (model)": scored["expected_spend"],
        "Past-year spend": scored["spend_365d"],
        "Recency rule": p_rule,
    }
    coverage = {name: revenue_coverage(actual, r) for name, r in rankings.items()}
    coverage["Random choice (average)"] = int(len(scored) * TOP_SHARE) / len(scored)
    coverage["Best possible (perfect knowledge)"] = revenue_coverage(actual, actual)

    calls = contact_list(scored, WEEKLY_LIST_SIZE).index
    top_1pct = actual >= actual.quantile(0.99)
    table = calibration_table(bought, p)
    report = {
        "cutoff": TEST_CUTOFF,
        "customers": len(scored),
        "chosen_model": model["name"],
        "purchase": {
            model["name"]: score_probability(bought, p),
            "Recency rule": score_probability(bought, p_rule),
        },
        "roc_auc_gain_95ci": bootstrap_difference(roc_auc_score, bought, p, p_rule),
        "calibration": table,
        "value": {
            "Model": score_value(actual, scored["expected_spend"]),
            "Average of all customers": score_value(actual, model["average_spend"]),
            "Customer's own past average": score_value(actual, own_average(scored)),
        },
        "top_1pct_buyers_share_of_revenue": actual[top_1pct].sum() / actual.sum(),
        "revenue_in_top_20pct": coverage,
        "coverage_gain_vs_recency_95ci": bootstrap_difference(
            revenue_coverage, actual, scored["expected_spend"], p_rule),
        "coverage_gain_vs_past_spend_95ci": bootstrap_difference(
            revenue_coverage, actual, scored["expected_spend"], scored["spend_365d"]),
        "contact_list": {
            "size": len(calls),
            "bought_in_90_days": float(bought[calls].mean()),
            "average_predicted_chance": float(p[calls].mean()),
            "share_of_real_revenue": actual[calls].sum() / actual.sum(),
        },
    }
    (REPORTS / "final_test.json").write_text(json.dumps(rounded(report), indent=2))
    save_figures(table, actual, rankings)
    print(json.dumps(rounded(report), indent=2))


if __name__ == "__main__":
    main()
