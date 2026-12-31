"""Read-only scoring tools: churn risk, drivers, and what-if scores."""

import pandas as pd

from data import load_customers, split_customers
from model import SELECTED, design_matrix, fit_model

# Changeable - everything in the model except tenure
CHANGEABLE = [variable for variable in SELECTED if variable != "tenure_group"]

# Customers - test set only, so the model never saw their outcome
TRAIN, _test = split_customers(load_customers())
CUSTOMERS = _test.drop(columns="Churn").set_index("customerID")
MODEL = fit_model(TRAIN)

# Label - shown wherever the app lists customers
HISTORICAL_NOTE = (
    f"Historical sample data. {_test['Churn'].sum():,} of these {len(_test):,} customers "
    "have already left, so this is a demo, not a live call list."
)


def find_customer(customer_id: str) -> pd.DataFrame:
    """One-row table for a customer."""
    if customer_id not in CUSTOMERS.index:
        raise ValueError(f"No customer with ID {customer_id}")
    return CUSTOMERS.loc[[customer_id]]


def leave_in_100(customer: pd.DataFrame) -> int:
    """Predicted number of leavers per 100 similar customers."""
    churn_prob = MODEL.predict_proba(design_matrix(customer, SELECTED))[0, 1]
    return round(100 * churn_prob)


def risk_level(leavers: int) -> str:
    """Risk level from playbook rule RET-4."""
    if leavers >= 50:
        return "High"
    if leavers >= 30:
        return "Medium"
    return "Low"


def score_everyone() -> pd.DataFrame:
    """Every customer's risk, highest first, biggest bill first in a tie."""
    churn_prob = MODEL.predict_proba(design_matrix(CUSTOMERS, SELECTED))[:, 1]
    scores = CUSTOMERS[["tenure", "MonthlyCharges"]].assign(
        leave_in_100=(100 * churn_prob).round().astype(int)
    )
    return scores.assign(level=scores["leave_in_100"].map(risk_level)).sort_values(
        ["leave_in_100", "MonthlyCharges"], ascending=False
    )


def churn_drivers(customer: pd.DataFrame) -> list[dict]:
    """What raises or lowers risk, strongest first."""
    # Effect - coefficient times distance from the average customer
    x = design_matrix(customer, SELECTED).iloc[0]
    average = design_matrix(TRAIN, SELECTED).mean()
    effect = (x - average) * MODEL.coef_[0]

    # Whole variables - sum the effects of each variable's dummies
    totals = pd.Series(
        {v: effect[effect.index.str.startswith(f"{v}_")].sum() for v in SELECTED}
    ).sort_values(key=abs, ascending=False)

    return [
        {
            "factor": variable,
            "value": customer[variable].iloc[0],
            "effect": "raises risk" if total > 0 else "lowers risk",
        }
        for variable, total in totals.items()
    ]


def score_customer(customer_id: str) -> dict:
    """Churn risk, drivers, and profile for one customer."""
    customer = find_customer(customer_id)
    return {
        "customer_id": customer_id,
        "leave_in_100": leave_in_100(customer),
        "drivers": churn_drivers(customer),
        "profile": customer.drop(columns="tenure_group").iloc[0].to_dict(),
    }


def what_if(customer_id: str, changes: dict[str, str]) -> dict:
    """Model estimate for a customer with some services changed."""
    customer = find_customer(customer_id)

    # Validation - changeable variables and known levels only
    if not changes:
        raise ValueError("changes is empty")
    for variable, value in changes.items():
        if variable not in CHANGEABLE:
            raise ValueError(f"Cannot change {variable}. Choose from {CHANGEABLE}")
        levels = list(customer[variable].cat.categories)
        if value not in levels:
            raise ValueError(f"{variable} must be one of {levels}, got {value}")

    # Changed copy - same category levels as the original
    changed = customer.copy()
    for variable, value in changes.items():
        changed[variable] = pd.Categorical([value], customer[variable].cat.categories)

    # Impossible combinations - add-ons without the service they need
    row = changed.iloc[0]
    if row["InternetService"] == "No" and "Yes" in (
        row["OnlineSecurity"],
        row["StreamingMovies"],
    ):
        raise ValueError("OnlineSecurity and StreamingMovies need internet service")
    if row["PhoneService"] == "No" and row["MultipleLines"] == "Yes":
        raise ValueError("MultipleLines needs phone service")

    return {
        "customer_id": customer_id,
        "changes": changes,
        "leave_in_100_now": leave_in_100(customer),
        "leave_in_100_if_changed": leave_in_100(changed),
        "note": "Model estimate from past patterns. Not proof that the change lowers churn.",
    }
