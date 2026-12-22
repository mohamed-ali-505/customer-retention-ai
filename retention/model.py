"""The candidate models, how they are scored, and how a trained model is used."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from retention.config import MODELS, SEED, TOP_SHARE, WINDOW_DAYS
from retention.features import build_features, build_outcomes

MODEL_PATH = MODELS / "model.joblib"


def only_recency(x: pd.DataFrame) -> pd.DataFrame:
    return x[["recency_days"]]


def candidates() -> dict:
    """Ordered from simplest to most complex."""
    return {
        # Same ranking as sorting by days since the last order. The one-variable
        # regression only turns the days into a probability.
        "Recency rule": make_pipeline(
            FunctionTransformer(only_recency), FunctionTransformer(np.log1p), LogisticRegression()
        ),
        "Logistic Regression": make_pipeline(
            FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, n_jobs=2, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=50, random_state=SEED
        ),
    }


def make_dataset(sales: pd.DataFrame, cutoffs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stack features and outcomes for several cutoff dates."""
    x, y = [], []
    for cutoff in map(pd.Timestamp, cutoffs):
        features = build_features(sales, cutoff)
        x.append(features)
        y.append(build_outcomes(sales, cutoff, features.index))
    return pd.concat(x), pd.concat(y)


def fit_value_model(x: pd.DataFrame, future_spend: pd.Series, cap: float | None = None):
    """Expected spend IF the customer buys. Trained on buyers only.

    Gamma loss fits money: always positive, and errors grow with the size of the amount.
    """
    buyers = future_spend > 0
    target = future_spend[buyers].clip(upper=cap)
    model = HistGradientBoostingRegressor(
        loss="gamma", learning_rate=0.05, max_iter=100, max_leaf_nodes=8, min_samples_leaf=50,
        random_state=SEED,
    )
    return model.fit(x[buyers], target)


def own_average(x: pd.DataFrame) -> pd.Series:
    """Simple value baseline: the customer's own past spend per 90 days."""
    return x["spend"] / x["tenure_days"].clip(lower=WINDOW_DAYS) * WINDOW_DAYS


def score_probability(bought: pd.Series, p: np.ndarray) -> dict:
    predicted = p >= 0.5
    return {
        "roc_auc": roc_auc_score(bought, p),
        "pr_auc": average_precision_score(bought, p),
        "precision": precision_score(bought, predicted, zero_division=0),
        "recall": recall_score(bought, predicted),
        "brier": brier_score_loss(bought, p),
        "mean_predicted": p.mean(),
        "actual_rate": bought.mean(),
    }


def score_value(actual: pd.Series, estimate) -> dict:
    """Errors for everyone, and again without the 1% of customers who spent the most."""
    error = np.abs(actual - estimate)
    normal = actual < actual.quantile(0.99)
    return {
        "mae": error.mean(),
        "mae_without_top_1pct": error[normal].mean(),
        "rmse": np.sqrt((error**2).mean()),
        "predicted_total_vs_actual": np.mean(estimate) / actual.mean(),
    }


def revenue_coverage(actual: np.ndarray, ranking: np.ndarray, share: float = TOP_SHARE) -> float:
    """Share of real future revenue that came from the top-ranked customers."""
    actual, ranking = np.asarray(actual), np.asarray(ranking)
    top = np.argsort(-ranking, kind="stable")[: int(len(actual) * share)]
    return actual[top].sum() / actual.sum()


def rounded(value, digits: int = 4):
    """Round every number in a nested result before saving it."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, (float, np.floating)) else value


def load_model() -> dict:
    return joblib.load(MODEL_PATH)
