# Sample input transactions and expected output

Outputs were produced by the saved model. Percentages are model scores, not real-world fraud risk. They can change if you retrain with different data or library versions.

## Sample 1: routine grocery purchase

| Field | Value |
|---|---|
| Transaction_Amount | 850 |
| Transaction_Type | UPI |
| Account_Age_Days | 1200 |
| Transaction_Hour | 14 |
| Location_Mismatch | 0 |
| Failed_Transactions | 0 |
| Merchant_Category | Grocery |
| Device_Changed | 0 |
| Previous_Transaction_Amount | 900 |

**Expected output:** Legitimate (fraud probability 0.5%)

## Sample 2: night transfer from a new device

| Field | Value |
|---|---|
| Transaction_Amount | 48000 |
| Transaction_Type | Online Transfer |
| Account_Age_Days | 35 |
| Transaction_Hour | 2 |
| Location_Mismatch | 1 |
| Failed_Transactions | 3 |
| Merchant_Category | Electronics |
| Device_Changed | 1 |
| Previous_Transaction_Amount | 1200 |

**Expected output:** Fraudulent (fraud probability 100.0%)

## Sample 3: normal utility bill

| Field | Value |
|---|---|
| Transaction_Amount | 1500 |
| Transaction_Type | Card Payment |
| Account_Age_Days | 900 |
| Transaction_Hour | 11 |
| Location_Mismatch | 0 |
| Failed_Transactions | 0 |
| Merchant_Category | Utilities |
| Device_Changed | 0 |
| Previous_Transaction_Amount | 1450 |

**Expected output:** Legitimate (fraud probability 2.2%)

## Sample 4: risky gaming wallet payment

| Field | Value |
|---|---|
| Transaction_Amount | 15000 |
| Transaction_Type | Wallet |
| Account_Age_Days | 60 |
| Transaction_Hour | 3 |
| Location_Mismatch | 1 |
| Failed_Transactions | 2 |
| Merchant_Category | Gaming |
| Device_Changed | 1 |
| Previous_Transaction_Amount | 2000 |

**Expected output:** Fraudulent (fraud probability 100.0%)

## Sample 5: moderate risk (new location, late evening)

| Field | Value |
|---|---|
| Transaction_Amount | 3000 |
| Transaction_Type | Card Payment |
| Account_Age_Days | 700 |
| Transaction_Hour | 22 |
| Location_Mismatch | 1 |
| Failed_Transactions | 0 |
| Merchant_Category | Travel |
| Device_Changed | 0 |
| Previous_Transaction_Amount | 6000 |

**Expected output:** Legitimate (fraud probability 22.4%)

## Invalid input examples

| Input | Result |
|---|---|
| Transaction_Hour = 25 | Rejected: Transaction_Hour must be between 0 and 23. |
| Transaction_Amount = -5 | Rejected: Transaction_Amount must be between 0.01 and 10000000. |
| Merchant_Category = Unknown | Rejected: Merchant_Category must be one of: Grocery, Electronics, Travel, Gaming, Fashion, Dining, Utilities, Jewellery. |
| Failed_Transactions = 1.5 | Rejected: Failed_Transactions must be a whole number. |
