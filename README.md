# AI-Based Fraud Detection System Using Machine Learning

An internship project that classifies financial transactions as **legitimate** or **fraudulent**, with a Streamlit dashboard.

> **Dataset notice:** the dataset is **synthetic** and intended **for educational purposes only**. It has no real customers or transactions. Results do not indicate real-world performance. Do not use this system for real financial decisions.

## Setup

You need **Python 3.11 or later** (developed with 3.13) and internet access to install packages.

1. Unzip the project and open a terminal in the `AI_Fraud_Detection` folder.
2. Create and activate a virtual environment.

   Windows (Command Prompt):
   ```
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```
   Windows PowerShell: use `.venv\Scripts\Activate.ps1`.

   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the packages:
   ```
   python -m pip install -r requirements.txt
   ```
4. **Recommended:** rebuild the model on your own computer:
   ```
   python src/train_model.py
   ```
5. Start the app:
   ```
   python -m streamlit run app.py
   ```
   Open the address shown in the terminal (usually http://localhost:8501). Press `Ctrl+C` to stop.

## Other commands

| Command | What it does |
|---|---|
| `python src/generate_dataset.py` | Recreates the dataset (overwrites the CSV) |
| `python src/train_model.py` | Retrains; overwrites the model, charts and classification reports |
| `python src/fraud_prediction.py` | Predicts the five sample transactions |
| `python src/fraud_prediction.py my_input.json` | Predicts your own JSON object or list |

The report and slides contain fixed numbers. If you change the data or models, update them by hand.

## Results (400 held-out synthetic transactions, 57 fraudulent)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.838 | 0.462 | 0.842 | 0.596 | 0.922 |
| Random Forest | 0.828 | 0.445 | 0.860 | 0.587 | 0.916 |
| Decision Tree | 0.780 | 0.363 | 0.719 | 0.482 | 0.860 |

- **Selection rule:** average of fraud recall and F1 from 5-fold cross-validation on training data only.
- Random Forest has slightly higher test recall. The difference between the top two is small.
- Precision is low: more than half of fraud alerts are false.
- Always predicting "legitimate" gives 0.858 accuracy but detects no fraud.
- Scores come from class-weighted models and are not calibrated real-world probabilities.
- The log transform of amounts was added after an early test run, so test results may be slightly optimistic.

## Project structure

```
AI_Fraud_Detection/
├── dataset/fraud_detection_dataset.csv   2,000 synthetic rows
├── models/fraud_detection_model.pkl      preprocessing + model + metrics
├── src/
│   ├── generate_dataset.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── fraud_prediction.py
├── docs/                                 diagrams, charts, samples, viva Q&A
├── app.py
├── requirements.txt
├── README.md
├── project_report.docx
├── project_presentation.pptx
└── .gitignore
```

## Before submitting

- Replace every `[placeholder]` in the report and on the first slide.
- Replace the certificate page with your official certificate.
- Run the app and insert your screenshots into the report's five boxes.
- Read the code so you can explain it, and follow your institution's rules on AI assistance.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit` is not recognised | Activate the virtual environment and use `python -m streamlit run app.py` |
| Model version or loading error | Run `python src/train_model.py`, then restart the app |
| Package install fails | Check `python --version` is 3.11+ and upgrade pip: `python -m pip install --upgrade pip` |
| Port already in use | `python -m streamlit run app.py --server.port 8502` |

**Security:** `.pkl` files can run code when loaded. Load only model files you created or trust.
