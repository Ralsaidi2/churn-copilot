"""Churn model: variable selection and final fit."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

from assumptions import ALPHA, cooks_distance, log_likelihood, vif_table
from data import load_customers, split_customers

# Not candidates - ID, outcome, raw tenure (binned), charges (extreme VIF)
EXCLUDED = ["customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"]

# Final variables - result of select_variables on the training data
SELECTED = [
    "tenure_group",
    "InternetService",
    "Contract",
    "PaperlessBilling",
    "StreamingMovies",
    "OnlineSecurity",
    "PaymentMethod",
    "MultipleLines",
]


def design_matrix(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Dummy columns for the chosen variables, first level dropped."""
    return pd.get_dummies(df[variables], drop_first=True, dtype=float)


def lrt_table(train: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Likelihood-ratio test for removing each whole variable."""
    full = design_matrix(train, variables)
    full_ll = log_likelihood(full, train["Churn"])

    rows = []
    for variable in variables:
        # LRT - twice the log-likelihood lost without this variable
        reduced = design_matrix(train, [v for v in variables if v != variable])
        lrt = 2 * (full_ll - log_likelihood(reduced, train["Churn"]))
        df = full.shape[1] - reduced.shape[1]
        rows.append([variable, lrt, df, chi2.sf(lrt, df)])

    return (
        pd.DataFrame(rows, columns=["variable", "lrt", "df", "p_value"])
        .set_index("variable")
        .sort_values("p_value", ascending=False)
    )


def select_variables(train: pd.DataFrame) -> list[str]:
    """Backward selection with whole-variable LRTs."""
    variables = list(train.columns.drop(EXCLUDED))

    while True:
        # Stop - every remaining variable passes
        table = lrt_table(train, variables)
        weakest = table.index[0]
        p_value = table.loc[weakest, "p_value"]
        if p_value < ALPHA:
            return variables

        # Remove - variable with the highest p-value
        print(f"removed {weakest} (p = {p_value:.4f})")
        variables.remove(weakest)


def joint_test(train: pd.DataFrame) -> dict[str, float]:
    """Likelihood-ratio test of all the removed variables together."""
    everything = design_matrix(train, list(train.columns.drop(EXCLUDED)))
    selected = design_matrix(train, SELECTED)
    lrt = 2 * (
        log_likelihood(everything, train["Churn"]) - log_likelihood(selected, train["Churn"])
    )
    df = everything.shape[1] - selected.shape[1]
    return {"lrt": lrt, "df": df, "p_value": chi2.sf(lrt, df)}


def fit_model(train: pd.DataFrame) -> LogisticRegression:
    """Unpenalized logistic regression on the selected variables."""
    model = LogisticRegression(alpha=0, tol=1e-8, max_iter=5000)
    return model.fit(design_matrix(train, SELECTED), train["Churn"])


if __name__ == "__main__":
    train, _ = split_customers(load_customers())

    # Selection - remove the weakest variable until all pass
    selected = select_variables(train)
    if set(selected) != set(SELECTED):
        raise ValueError(f"SELECTED is out of date. Selection gives {selected}")
    print(lrt_table(train, SELECTED).to_string())
    joint = joint_test(train)
    print(f"Removed variables together: p = {joint['p_value']:.5f}")

    # Multicollinearity - one VIF per selected variable
    print(vif_table(train[SELECTED]).round(2).to_string())

    x = design_matrix(train, SELECTED)
    model = fit_model(train)

    # Odds ratios - above 1 means higher churn odds than the dropped level
    print(pd.Series(np.exp(model.coef_[0]), index=x.columns).round(2).to_string())

    # Influence - five most influential customers
    cooks = cooks_distance(x, train["Churn"], model.predict_proba(x)[:, 1])
    print(cooks.nlargest(5).to_string())
