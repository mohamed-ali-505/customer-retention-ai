"""Compare models on the validation cutoff, choose one, then fit the final models.

The test cutoff is never built here. Run: python -m retention.train
"""
import json

import joblib

from retention.config import REPORTS, TEST_CUTOFF, TRAIN_CUTOFFS, VALIDATION_CUTOFF
from retention.data import load_sales
from retention.model import (
    MODEL_PATH,
    candidates,
    fit_value_model,
    make_dataset,
    own_average,
    revenue_coverage,
    rounded,
    score_probability,
    score_value,
)

# A more complex model must beat a simpler one by more than this to be chosen.
MIN_GAIN = 0.01


def choose(results: dict) -> str:
    """The simplest candidate whose PR-AUC is within MIN_GAIN of the best one."""
    best = max(r["pr_auc"] for r in results.values())
    return next(name for name, r in results.items() if r["pr_auc"] >= best - MIN_GAIN)


def main() -> None:
    sales = load_sales()
    x_train, y_train = make_dataset(sales, TRAIN_CUTOFFS)
    x_val, y_val = make_dataset(sales, [VALIDATION_CUTOFF])

    probabilities, results = {}, {}
    for name, model in candidates().items():
        model.fit(x_train, y_train["bought"])
        probabilities[name] = model.predict_proba(x_val)[:, 1]
        results[name] = score_probability(y_val["bought"], probabilities[name])
        results[name]["revenue_in_top_20pct"] = revenue_coverage(
            y_val["future_spend"], probabilities[name]
        )
    chosen = choose(results)
    p = probabilities[chosen]

    # Value: does capping the very large buyers in training help?
    actual = y_val["future_spend"]
    cap = y_train.loc[y_train["future_spend"] > 0, "future_spend"].quantile(0.99)
    spend_if_buys = {
        "Model, large buyers capped": fit_value_model(x_train, y_train["future_spend"], cap),
        "Model, not capped": fit_value_model(x_train, y_train["future_spend"]),
    }
    estimates = {name: p * m.predict(x_val) for name, m in spend_if_buys.items()}
    value_results = {name: score_value(actual, e) for name, e in estimates.items()}
    use_cap = (value_results["Model, large buyers capped"]["mae"]
               < value_results["Model, not capped"]["mae"])
    value_results["Average of all customers"] = score_value(actual, y_train["future_spend"].mean())
    value_results["Customer's own past average"] = score_value(actual, own_average(x_val))

    spend = spend_if_buys["Model, large buyers capped" if use_cap else "Model, not capped"].predict(x_val)
    coverage = {
        "Expected spend (chance x spend if buys)": revenue_coverage(actual, p * spend),
        "Risk x spend if buys": revenue_coverage(actual, (1 - p) * spend),
        "Past-year spend": revenue_coverage(actual, x_val["spend_365d"]),
        "Recency rule": results["Recency rule"]["revenue_in_top_20pct"],
    }

    # Refit on every window that ends before the test cutoff.
    x_all, y_all = make_dataset(sales, TRAIN_CUTOFFS + [VALIDATION_CUTOFF])
    cap_all = y_all.loc[y_all["future_spend"] > 0, "future_spend"].quantile(0.99) if use_cap else None
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": chosen,
            "purchase": candidates()[chosen].fit(x_all, y_all["bought"]),
            "recency_rule": candidates()["Recency rule"].fit(x_all, y_all["bought"]),
            "value": fit_value_model(x_all, y_all["future_spend"], cap_all),
            "average_spend": y_all["future_spend"].mean(),
            "typical_customer": x_all.median(),
            "valid_from": TEST_CUTOFF,
        },
        MODEL_PATH,
    )

    report = {
        "train_cutoffs": TRAIN_CUTOFFS,
        "validation_cutoff": VALIDATION_CUTOFF,
        "train_rows": len(x_train),
        "validation_customers": len(x_val),
        "purchase_models": results,
        "chosen_model": chosen,
        "choice_rule": f"Simplest model within {MIN_GAIN} PR-AUC of the best",
        "value_models": value_results,
        "value_cap_used": bool(use_cap),
        "revenue_in_top_20pct": coverage,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "validation.json").write_text(json.dumps(rounded(report), indent=2))
    print(json.dumps(rounded(report), indent=2))


if __name__ == "__main__":
    main()
