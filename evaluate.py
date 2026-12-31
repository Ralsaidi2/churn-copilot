"""Final test set evaluation: AUC and calibration."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import load_customers, split_customers
from model import SELECTED, design_matrix, fit_model

BOOTSTRAP_SAMPLES = 2000


def calibration_table(churn: pd.Series, churn_prob: np.ndarray) -> pd.DataFrame:
    """Predicted and actual churn rates in ten risk groups."""
    # Risk groups - ten equal-sized groups, lowest to highest risk
    group = pd.qcut(churn_prob, 10, labels=range(1, 11))

    return (
        pd.DataFrame({"group": group, "predicted": churn_prob, "actual": churn})
        .groupby("group", observed=True)
        .agg(
            customers=("actual", "size"),
            predicted=("predicted", "mean"),
            actual=("actual", "mean"),
        )
    )


def auc_interval(churn: np.ndarray, churn_prob: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval for AUC."""
    # Bootstrap - redraw the customers with replacement and rescore
    rng = np.random.default_rng(0)
    aucs = []
    for _ in range(BOOTSTRAP_SAMPLES):
        rows = rng.integers(0, len(churn), len(churn))
        aucs.append(roc_auc_score(churn[rows], churn_prob[rows]))
    low, high = np.percentile(aucs, [2.5, 97.5])
    return low, high


if __name__ == "__main__":
    train, test = split_customers(load_customers())
    model = fit_model(train)
    churn_prob = model.predict_proba(design_matrix(test, SELECTED))[:, 1]

    train_prob = model.predict_proba(design_matrix(train, SELECTED))[:, 1]

    print(f"Trained on {len(train):,} customers, tested on {len(test):,}")
    print(f"Test customers who left: {test['Churn'].sum():,}")

    # AUC - training, then test with its interval
    low, high = auc_interval(test["Churn"].to_numpy(), churn_prob)
    print(f"Training AUC: {roc_auc_score(train['Churn'], train_prob):.3f}")
    print(f"Test AUC: {roc_auc_score(test['Churn'], churn_prob):.3f}")
    print(f"95% interval: {low:.3f} to {high:.3f}")
    print(calibration_table(test["Churn"], churn_prob).round(3).to_string())
