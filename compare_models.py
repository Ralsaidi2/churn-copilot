"""Compare models and risk cutoffs by cross-validation on the training data."""

from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from data import SEED, load_customers, split_customers
from model import design_matrix, select_variables

CUTOFFS = [30, 40, 50, 60, 70]
BOOSTING_OPTIONS = {
    "learning_rate": [0.03, 0.1],
    "max_depth": [2, 3],
    "max_iter": [100, 200],
}


def logistic_probs(fit: pd.DataFrame, held_out: pd.DataFrame) -> np.ndarray:
    """Churn probabilities from logistic regression, variables selected again."""
    # Quiet - hide the list of removed variables
    with redirect_stdout(None):
        variables = select_variables(fit)

    model = LogisticRegression(alpha=0, tol=1e-8, max_iter=5000)
    model.fit(design_matrix(fit, variables), fit["Churn"])
    return model.predict_proba(design_matrix(held_out, variables))[:, 1]


def boosting_probs(fit: pd.DataFrame, held_out: pd.DataFrame) -> np.ndarray:
    """Churn probabilities from gradient boosting, settings tuned again."""
    # Variables - all of them, with tenure and charges as plain numbers
    variables = list(fit.columns.drop(["customerID", "Churn", "tenure_group"]))
    search = GridSearchCV(
        HistGradientBoostingClassifier(random_state=SEED),
        BOOSTING_OPTIONS,
        scoring="roc_auc",
        cv=3,
    )
    search.fit(design_matrix(fit, variables), fit["Churn"])
    return search.predict_proba(design_matrix(held_out, variables))[:, 1]


def cross_validate(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AUC in each round, and every customer's held-out probabilities."""
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    probs = pd.DataFrame(index=train.index, columns=["logistic", "boosting"], dtype=float)
    aucs = []

    for fit_rows, held_out_rows in folds.split(train, train["Churn"]):
        fit, held_out = train.iloc[fit_rows], train.iloc[held_out_rows]

        # Held-out customers - never used to fit, select, or tune
        round_probs = {
            "logistic": logistic_probs(fit, held_out),
            "boosting": boosting_probs(fit, held_out),
        }
        for name, churn_prob in round_probs.items():
            probs.loc[held_out.index, name] = churn_prob
        aucs.append({n: roc_auc_score(held_out["Churn"], p) for n, p in round_probs.items()})

    return pd.DataFrame(aucs), probs


def cutoff_table(churn: pd.Series, churn_prob: pd.Series) -> pd.DataFrame:
    """Who gets flagged if high risk starts at each cutoff, in percent."""
    leavers = (100 * churn_prob).round()
    rows = [
        {
            "cutoff": cutoff,
            "customers_flagged": (leavers >= cutoff).mean(),
            "leavers_caught": (leavers[churn == 1] >= cutoff).mean(),
            "flagged_who_leave": churn[leavers >= cutoff].mean(),
        }
        for cutoff in CUTOFFS
    ]
    return pd.DataFrame(rows).set_index("cutoff").mul(100).round(0).astype(int)


if __name__ == "__main__":
    train, _ = split_customers(load_customers())
    aucs, probs = cross_validate(train)
    print(aucs.round(3).to_string())
    print(f"Average AUC\n{aucs.mean().round(3).to_string()}")
    print(cutoff_table(train["Churn"], probs["logistic"]).to_string())
