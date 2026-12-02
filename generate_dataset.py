"""Create the SYNTHETIC fraud dataset (educational use only; no real transactions).

Each row's features are drawn at random. A hidden risk score then gives each row a
fraud probability, and the label is sampled from it. Because the label is random,
the two classes overlap and no model can be perfect.
"""
import numpy as np
import pandas as pd

from data_preprocessing import DATASET_PATH, MERCHANT_CATEGORIES, TRANSACTION_TYPES


def generate_dataset(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Return a reproducible synthetic transaction table."""
    rng = np.random.default_rng(seed)

    amount = np.clip(rng.lognormal(7.6, 1.1, n_rows), 10, 200000).round(2)
    previous = np.clip(amount * rng.lognormal(0, 0.8, n_rows), 10, 200000).round(2)
    txn_type = rng.choice(TRANSACTION_TYPES, n_rows, p=[0.35, 0.25, 0.20, 0.12, 0.08])
    merchant = rng.choice(MERCHANT_CATEGORIES, n_rows,
                          p=[0.22, 0.13, 0.10, 0.10, 0.14, 0.16, 0.08, 0.07])
    age = np.clip(rng.gamma(2.0, 350, n_rows), 1, 3650).astype(int)
    hour_weights = np.array([1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 7,
                             7, 7, 6, 6, 6, 7, 8, 8, 7, 5, 3, 2], dtype=float)
    hour = rng.choice(24, n_rows, p=hour_weights / hour_weights.sum())
    mismatch = rng.binomial(1, 0.13, n_rows)
    device = rng.binomial(1, 0.15, n_rows)
    failed = rng.choice(6, n_rows, p=[0.68, 0.18, 0.08, 0.035, 0.015, 0.01])

    # Hidden risk score: several weak signals plus two combined (interaction) effects.
    risk = (
        1.05 * (np.log(amount) - 7.6)
        + 2.1 * mismatch
        + 1.7 * device
        + 1.05 * failed
        + 1.5 * (hour <= 5)
        + 1.6 * (age < 120)
        + 0.5 * np.clip(np.log(amount / previous), -2, 2)
        + 1.5 * (mismatch & device)
        + 1.2 * ((amount > 5000) & (age < 365))
        + 0.7 * np.isin(merchant, ["Electronics", "Gaming", "Jewellery"])
        + 0.5 * np.isin(txn_type, ["Online Transfer", "Wallet"])
        + rng.normal(0, 0.5, n_rows)  # unexplained variation
    )
    # The offset controls how rare fraud is; the slope controls class overlap.
    probability = 1 / (1 + np.exp(-1.5 * (risk - 4.3)))
    is_fraud = rng.binomial(1, probability)

    return pd.DataFrame({
        "Transaction_ID": [f"TXN{i:06d}" for i in range(1, n_rows + 1)],
        "Transaction_Amount": amount,
        "Transaction_Type": txn_type,
        "Account_Age_Days": age,
        "Transaction_Hour": hour,
        "Location_Mismatch": mismatch,
        "Failed_Transactions": failed,
        "Merchant_Category": merchant,
        "Device_Changed": device,
        "Previous_Transaction_Amount": previous,
        "Is_Fraud": is_fraud,
    })


if __name__ == "__main__":
    data = generate_dataset()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATASET_PATH, index=False)
    print(f"Saved {len(data)} rows to {DATASET_PATH.name}; fraud rate {data.Is_Fraud.mean():.2%}")
