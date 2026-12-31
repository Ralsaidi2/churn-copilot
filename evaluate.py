"""Final test set evaluation: AUC and calibration."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data import load_customers, split_customers
from model import SELECTED, design_matrix, fit_model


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


if __name__ == "__main__":
    train, test = split_customers(load_customers())
    model = fit_model(train)
    churn_prob = model.predict_proba(design_matrix(test, SELECTED))[:, 1]

    print(f"Test AUC: {roc_auc_score(test['Churn'], churn_prob):.3f}")
    print(calibration_table(test["Churn"], churn_prob).round(3).to_string())
