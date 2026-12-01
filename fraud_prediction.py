"""Load the saved pipeline, validate user input and predict.

Command line:  python src/fraud_prediction.py            (runs the sample inputs)
               python src/fraud_prediction.py file.json  (one transaction or a list)
"""
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from data_preprocessing import (DOCS_DIR, MERCHANT_CATEGORIES, MODEL_PATH,
                                TRANSACTION_TYPES)

# (minimum, maximum, must be a whole number)
NUMERIC_RULES = {
    "Transaction_Amount": (0.01, 10_000_000, False),
    "Account_Age_Days": (0, 36_500, True),
    "Transaction_Hour": (0, 23, True),
    "Location_Mismatch": (0, 1, True),
    "Failed_Transactions": (0, 100, True),
    "Device_Changed": (0, 1, True),
    "Previous_Transaction_Amount": (0, 10_000_000, False),
}
CATEGORY_RULES = {"Transaction_Type": TRANSACTION_TYPES,
                  "Merchant_Category": MERCHANT_CATEGORIES}


def load_model(path: Path = MODEL_PATH) -> dict:
    """Load the model bundle. Only load .pkl files you trust."""
    if not Path(path).exists():
        raise FileNotFoundError("Model not found. Run: python src/train_model.py")
    try:
        bundle = joblib.load(path)
    except Exception as error:
        raise RuntimeError("The model file could not be loaded. Rebuild it with: "
                           "python src/train_model.py") from error
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"Model was trained with scikit-learn {bundle['sklearn_version']} but "
            f"{sklearn.__version__} is installed. Run: python src/train_model.py")
    return bundle


def validate_transaction(transaction: dict) -> dict:
    """Return cleaned values, or raise ValueError listing every problem."""
    if not isinstance(transaction, dict):
        raise ValueError("A transaction must be a set of named fields.")
    clean, errors = {}, []

    for field, (low, high, whole) in NUMERIC_RULES.items():
        raw = transaction.get(field)
        if raw is None or isinstance(raw, bool):
            errors.append(f"{field} is required and must be a number.")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"{field} must be a number.")
            continue
        if not math.isfinite(value) or not low <= value <= high:
            errors.append(f"{field} must be between {low} and {high}.")
        elif whole and not value.is_integer():
            errors.append(f"{field} must be a whole number.")
        else:
            clean[field] = int(value) if whole else value

    for field, allowed in CATEGORY_RULES.items():
        value = transaction.get(field)
        if value not in allowed:
            errors.append(f"{field} must be one of: {', '.join(allowed)}.")
        else:
            clean[field] = value

    if errors:
        raise ValueError(" ".join(errors))
    return clean


def range_warnings(transaction: dict, bundle: dict) -> list:
    """List values outside the training data, where predictions are less reliable."""
    return [f"{field} is outside the training range ({low:g} to {high:g})."
            for field, (low, high) in bundle["numeric_ranges"].items()
            if not low <= transaction[field] <= high]


def predict_transaction(transaction: dict, bundle: dict) -> dict:
    """Predict one transaction with the same pipeline that was used in training."""
    clean = validate_transaction(transaction)
    frame = pd.DataFrame([clean], columns=bundle["features"])
    fraud_probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    is_fraud = int(fraud_probability >= bundle["threshold"])
    return {"is_fraud": is_fraud,
            "label": "Fraudulent" if is_fraud else "Legitimate",
            "fraud_probability": fraud_probability,
            "legitimate_probability": 1 - fraud_probability,
            "warnings": range_warnings(clean, bundle)}


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS_DIR / "sample_transactions.json"
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        bundle = load_model()
        for item in content if isinstance(content, list) else [content]:
            result = predict_transaction(item, bundle)
            name = item.get("name", "Transaction")
            print(f"{name}: {result['label']} "
                  f"(fraud probability {result['fraud_probability']:.1%})")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
