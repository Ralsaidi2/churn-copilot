"""Logistic regression assumption checks, run on training data only."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data import load_customers, split_customers

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
ALPHA = 0.002
KNOTS = 5
SERVICES = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def separation_table(train: pd.DataFrame) -> pd.DataFrame:
    """Stayed and left counts for every category level."""
    # Long format - one row per customer per categorical variable
    long = (
        train.drop(columns=["customerID", *NUMERIC])
        .astype({"SeniorCitizen": str})
        .melt(id_vars="Churn", var_name="variable", value_name="level")
    )

    # Cross-tab - count of stayed and left in each level
    counts = pd.crosstab([long["variable"], long["level"]], long["Churn"])
    counts = counts.rename(columns={0: "stayed", 1: "left"}).rename_axis(columns=None)

    # Zero cell - nobody stayed or nobody left
    return counts.assign(
        churn_rate=counts["left"] / (counts["stayed"] + counts["left"]),
        zero_cell=(counts == 0).any(axis=1),
    )


def log_likelihood(x: pd.DataFrame | np.ndarray, y: pd.Series) -> float:
    """Log-likelihood of an unpenalized logistic regression."""
    model = make_pipeline(
        StandardScaler(), LogisticRegression(alpha=0, tol=1e-8, max_iter=5000)
    )
    model.fit(x, y)
    return -log_loss(y, model.predict_proba(x)[:, 1], normalize=False)


def linearity_table(train: pd.DataFrame) -> pd.DataFrame:
    """Likelihood-ratio test of a straight line against a spline."""
    rows = []
    for variable in NUMERIC:
        # Spline - cubic curve with knots at the quantiles
        line = train[[variable]]
        spline = SplineTransformer(
            n_knots=KNOTS, degree=3, knots="quantile", include_bias=False
        ).fit_transform(line)

        # LRT - twice the gain in log-likelihood from the curve
        lrt = 2 * (
            log_likelihood(spline, train["Churn"])
            - log_likelihood(line, train["Churn"])
        )
        extra_columns = spline.shape[1] - 1
        p_value = chi2.sf(lrt, extra_columns)
        rows.append([variable, lrt, extra_columns, p_value, p_value >= ALPHA])

    return pd.DataFrame(
        rows, columns=["variable", "lrt", "df", "p_value", "linear"]
    ).set_index("variable")


def vif_table(predictors: pd.DataFrame) -> pd.DataFrame:
    """One VIF per variable, with all of its dummies tested together."""
    # Dummies - one block of columns per variable, first level dropped
    blocks = {
        variable: pd.get_dummies(
            predictors[[variable]], drop_first=True, dtype=float
        ).columns
        for variable in predictors
    }
    corr = pd.get_dummies(predictors, drop_first=True, dtype=float).corr()

    rows = []
    for variable, block in blocks.items():
        # Generalized VIF - overlap between this block and all other columns
        others = corr.columns.difference(block)
        gvif = (
            np.linalg.det(corr.loc[block, block])
            * np.linalg.det(corr.loc[others, others])
            / np.linalg.det(corr)
        )

        # Per-column scale - comparable to an ordinary VIF
        rows.append([variable, len(block), gvif ** (1 / len(block))])

    return (
        pd.DataFrame(rows, columns=["variable", "df", "vif"])
        .set_index("variable")
        .sort_values("vif", ascending=False)
    )


def services_r_squared(train: pd.DataFrame) -> float:
    """Share of monthly charges explained by a customer's services."""
    services = pd.get_dummies(train[SERVICES], drop_first=True, dtype=float)
    line = LinearRegression().fit(services, train["MonthlyCharges"])
    return line.score(services, train["MonthlyCharges"])


def cooks_distance(x: pd.DataFrame, y: pd.Series, churn_prob: np.ndarray) -> pd.Series:
    """Influence of each customer on the fitted coefficients."""
    # Leverage - how unusual each customer's variables are
    columns = np.column_stack([np.ones(len(x)), x])
    weight = churn_prob * (1 - churn_prob)
    covariance = np.linalg.inv(columns.T @ (columns * weight[:, None]))
    leverage = weight * ((columns @ covariance) * columns).sum(axis=1)

    # Cook's distance - squared residual times leverage, per coefficient
    residual_sq = (y - churn_prob) ** 2 / weight
    return residual_sq * leverage / (1 - leverage) ** 2 / columns.shape[1]


if __name__ == "__main__":
    train, _ = split_customers(load_customers())
    print(separation_table(train).round(3).to_string())
    print(linearity_table(train).to_string())
    print(vif_table(train.drop(columns=["customerID", "Churn", "tenure"])).round(2))
    print(f"Monthly charges explained by services: R² = {services_r_squared(train):.3f}")
