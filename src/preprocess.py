"""Data loading, cleaning, stratified splitting, and preprocessing (Đinh Tuấn Thành)."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "Churn"
ID_COL = "customerID"
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
INTERNET_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_raw_data(raw_path: str | Path) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV file."""
    return pd.read_csv(Path(raw_path), encoding="utf-8")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Telco data, coerce TotalCharges, encode Churn, and consolidate collinear labels."""
    cleaned = df.copy()

    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    # Blank spaces correspond to tenure == 0 new subscribers with zero cumulative billing.
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce").fillna(0.0)

    if not pd.api.types.is_numeric_dtype(cleaned[TARGET_COL]):
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(str).str.strip().map({"Yes": 1, "No": 0}).astype(int)
    else:
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    # Normalize SeniorCitizen to Yes/No strings so OneHotEncoder(drop='if_binary') yields SeniorCitizen_Yes.
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({1: "Yes", 0: "No"})

    # Collapse redundant service-unavailable labels that duplicate InternetService=='No' or PhoneService=='No'.
    for col in INTERNET_SERVICE_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace({"No internet service": "No"})
    if "MultipleLines" in cleaned.columns:
        cleaned["MultipleLines"] = cleaned["MultipleLines"].replace({"No phone service": "No"})

    return cleaned


def split_and_save_data(
    raw_path: str | Path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    processed_dir: str | Path = "data/processed",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Clean raw data, perform an 80/20 stratified split before any fit, and save train/test CSVs."""
    raw_df = load_raw_data(raw_path)
    cleaned_df = clean_data(raw_df)

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=test_size,
        stratify=cleaned_df[TARGET_COL],
        random_state=random_state,
    )

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    test_df.to_csv(out_dir / "test.csv", index=False, encoding="utf-8")
    return train_df, test_df


def load_processed_data(
    processed_dir: str | Path = "data/processed",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load fixed train.csv and test.csv splits into (X_train, X_test, y_train, y_test)."""
    proc_path = Path(processed_dir)
    train_df = pd.read_csv(proc_path / "train.csv", encoding="utf-8")
    test_df = pd.read_csv(proc_path / "test.csv", encoding="utf-8")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    X_sample: pd.DataFrame | None = None,
    drop_mode: str | None = "if_binary",
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    if X_sample is not None:
        num_cols = [c for c in NUMERIC_COLS if c in X_sample.columns]
        cat_cols = [c for c in X_sample.columns if c not in num_cols]
    else:
        num_cols = list(NUMERIC_COLS)
        cat_cols = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop=drop_mode,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        verbose_feature_names_out=False,
    )
