"""Shared configuration, data loading, validation and preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# All paths are resolved from this file, so scripts work from any directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "dataset" / "fraud_detection_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_model.pkl"
DOCS_DIR = PROJECT_ROOT / "docs"

TRANSACTION_TYPES = ["UPI", "Card Payment", "Online Transfer", "ATM Withdrawal", "Wallet"]
MERCHANT_CATEGORIES = ["Grocery", "Electronics", "Travel", "Gaming", "Fashion",
                       "Dining", "Utilities", "Jewellery"]
CATEGORICAL_FEATURES = ["Transaction_Type", "Merchant_Category"]
NUMERIC_FEATURES = ["Transaction_Amount", "Account_Age_Days", "Transaction_Hour",
                    "Failed_Transactions", "Previous_Transaction_Amount"]
BINARY_FEATURES = ["Location_Mismatch", "Device_Changed"]
FEATURES = ["Transaction_Amount", "Transaction_Type", "Account_Age_Days",
            "Transaction_Hour", "Location_Mismatch", "Failed_Transactions",
            "Merchant_Category", "Device_Changed", "Previous_Transaction_Amount"]
TARGET = "Is_Fraud"
REQUIRED_COLUMNS = ["Transaction_ID", *FEATURES, TARGET]
RANDOM_STATE = 42


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the CSV and stop with a clear message if it is damaged."""
    if not Path(path).exists():
        raise FileNotFoundError(
            "Dataset not found. Run: python src/generate_dataset.py")
    data = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    if data["Transaction_ID"].duplicated().any():
        raise ValueError("Dataset contains duplicate Transaction_ID values.")
    if not set(data[TARGET].unique()) <= {0, 1}:
        raise ValueError("Is_Fraud must contain only 0 and 1.")
    numeric = data[NUMERIC_FEATURES + BINARY_FEATURES]
    if not all(pd.api.types.is_numeric_dtype(numeric[c]) for c in numeric):
        raise ValueError("A numeric column contains non-numeric values.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or (numeric < 0).any().any():
        raise ValueError("Numeric columns must be finite and non-negative.")
    return data


def split_data(data: pd.DataFrame):
    """Stratified 80/20 split. Transaction_ID is excluded: it is only a label."""
    return train_test_split(data[FEATURES], data[TARGET], test_size=0.20,
                            stratify=data[TARGET], random_state=RANDOM_STATE)


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """One-hot encode categories; transform numbers only for models that need it.

    Amounts are heavily skewed, so for Logistic Regression they are log-transformed
    before scaling. Tree models do not need either step.
    """
    amount_columns = ["Transaction_Amount", "Previous_Transaction_Amount"]
    other_numeric = [c for c in NUMERIC_FEATURES if c not in amount_columns]
    if scale_numeric:
        amount_step = Pipeline([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        numeric_step = StandardScaler()
    else:
        amount_step = numeric_step = "passthrough"
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
        ("amounts", amount_step, amount_columns),
        ("numeric", numeric_step, other_numeric),
        ("binary", "passthrough", BINARY_FEATURES),
    ])
