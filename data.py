"""Telco churn data: load and split."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "telco.csv"
TRAIN_FRACTION = 0.70
SEED = 42
TENURE_EDGES = [-1, 3, 6, 12, 24, 48, 60, 72]
TENURE_LABELS = ["0-3", "4-6", "7-12", "13-24", "25-48", "49-60", "61-72"]


def load_customers(path: Path = DATA_PATH) -> pd.DataFrame:
    """Raw CSV to clean DataFrame."""
    df = pd.read_csv(path)

    # Validation - unique IDs, no missing values, churn is Yes or No
    if df["customerID"].duplicated().any():
        raise ValueError("customerID contains duplicates")
    if df.isna().any(axis=None):
        raise ValueError("Unexpected missing values in the raw file")
    if set(df["Churn"]) != {"Yes", "No"}:
        raise ValueError(f"Churn must be Yes/No, got {set(df['Churn'])}")

    # Blank TotalCharges - allowed only when tenure is 0
    blank = df["TotalCharges"].str.strip() == ""
    if not blank.equals(df["tenure"] == 0):
        raise ValueError("Blank TotalCharges should match tenure == 0 exactly")

    # Duplicate levels - no internet or phone service becomes No
    df = df.replace({"No internet service": "No", "No phone service": "No"})

    # Tenure range - bins cover 0 to 72 months
    if not df["tenure"].between(0, 72).all():
        raise ValueError("tenure must be between 0 and 72 months")

    # Text columns - fixed category levels, so one customer gets every dummy
    text_columns = df.columns.drop(
        ["customerID", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
    )
    df = df.astype({column: "category" for column in text_columns})

    # Type conversion - blank charges to 0, churn Yes/No to 1/0, tenure to bins
    return df.assign(
        TotalCharges=pd.to_numeric(df["TotalCharges"].mask(blank, "0")),
        Churn=(df["Churn"] == "Yes").astype(int),
        tenure_group=pd.cut(df["tenure"], TENURE_EDGES, labels=TENURE_LABELS),
    )


def split_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 70/30 train/test split."""
    # Train - random 70% of churners and 70% of non-churners
    train = df.groupby("Churn").sample(frac=TRAIN_FRACTION, random_state=SEED)

    # Test - everyone not in train
    test = df.drop(train.index)
    return train, test
