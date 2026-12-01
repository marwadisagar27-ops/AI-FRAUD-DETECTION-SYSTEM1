"""Streamlit dashboard. Run from the project folder:  streamlit run app.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from data_preprocessing import MERCHANT_CATEGORIES, TRANSACTION_TYPES, load_dataset
from fraud_prediction import load_model, predict_transaction

COLORS = {"Legitimate": "#2e7d32", "Fraudulent": "#c62828"}
ORDER = list(COLORS)
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

st.set_page_config(page_title="AI Fraud Detection", page_icon="🛡️", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def get_data() -> pd.DataFrame:
    data = load_dataset()
    data["Class"] = data["Is_Fraud"].map({0: "Legitimate", 1: "Fraudulent"})
    return data


@st.cache_resource
def get_model() -> dict:
    return load_model()


def show(figure) -> None:
    """Draw a Matplotlib figure and free its memory."""
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)


def class_count_chart(data: pd.DataFrame):
    figure, axis = plt.subplots(figsize=(6, 4))
    counts = data["Class"].value_counts().reindex(ORDER, fill_value=0)
    bars = axis.bar(ORDER, counts, color=[COLORS[c] for c in ORDER])
    axis.bar_label(bars)
    axis.set(title="Legitimate vs fraudulent", ylabel="Transactions")
    return figure


def fraud_rate_chart(data: pd.DataFrame, column: str, title: str):
    figure, axis = plt.subplots(figsize=(6, 4))
    rates = data.groupby(column)["Is_Fraud"].mean().mul(100)
    if column != "Transaction_Hour":
        rates = rates.sort_values()
        axis.barh(rates.index.astype(str), rates.values, color="#2a78d6")
        axis.set_xlabel("Fraud rate (%)")
    else:
        axis.bar(rates.index, rates.values, color="#2a78d6")
        axis.set(xlabel="Hour of day", ylabel="Fraud rate (%)")
    axis.set_title(title)
    return figure


def dashboard_page(data: pd.DataFrame) -> None:
    st.title("🛡️ AI-Based Fraud Detection System Using Machine Learning")
    st.write("Overview of the transaction dataset.")
    total, fraud = len(data), int(data["Is_Fraud"].sum())
    cards = st.columns(4)
    cards[0].metric("Total transactions", f"{total:,}")
    cards[1].metric("Fraudulent", f"{fraud:,}")
    cards[2].metric("Legitimate", f"{total - fraud:,}")
    cards[3].metric("Fraud percentage", f"{fraud / total:.2%}")

    left, right = st.columns(2)
    with left:
        show(class_count_chart(data))
        show(fraud_rate_chart(data, "Transaction_Hour", "Fraud rate by hour"))
    with right:
        show(fraud_rate_chart(data, "Transaction_Type", "Fraud rate by transaction type"))
        show(fraud_rate_chart(data, "Merchant_Category", "Fraud rate by merchant category"))


def prediction_page() -> None:
    st.title("🔍 Fraud Prediction")
    try:
        bundle = get_model()
    except (OSError, RuntimeError) as error:
        st.error(str(error))
        return
    st.caption(f"Model in use: {bundle['model_name']}")

    with st.form("transaction_form"):
        left, right = st.columns(2)
        with left:
            amount = st.number_input("Transaction amount", min_value=0.0,
                                     max_value=10_000_000.0, value=2500.0, step=100.0)
            previous = st.number_input("Previous transaction amount", min_value=0.0,
                                       max_value=10_000_000.0, value=2000.0, step=100.0)
            txn_type = st.selectbox("Transaction type", TRANSACTION_TYPES)
            merchant = st.selectbox("Merchant category", MERCHANT_CATEGORIES)
        with right:
            age = st.number_input("Account age (days)", min_value=0,
                                  max_value=36_500, value=500, step=1)
            hour = st.slider("Transaction hour (0-23)", 0, 23, 14)
            failed = st.number_input("Recent failed transactions", min_value=0,
                                     max_value=100, value=0, step=1)
            mismatch = st.selectbox("Location mismatch?", ["No", "Yes"])
            device = st.selectbox("Device changed?", ["No", "Yes"])
        submitted = st.form_submit_button("Check transaction")

    if not submitted:
        return
    transaction = {
        "Transaction_Amount": amount, "Transaction_Type": txn_type,
        "Account_Age_Days": age, "Transaction_Hour": hour,
        "Location_Mismatch": int(mismatch == "Yes"), "Failed_Transactions": failed,
        "Merchant_Category": merchant, "Device_Changed": int(device == "Yes"),
        "Previous_Transaction_Amount": previous,
    }
    try:
        result = predict_transaction(transaction, bundle)
    except ValueError as error:
        st.error(f"Invalid input: {error}")
        return

    probability = result["fraud_probability"]
    if result["is_fraud"]:
        st.error("🚨 FRAUD ALERT: this transaction is predicted as FRAUDULENT.")
    else:
        st.success("✅ This transaction is predicted as LEGITIMATE.")
    first, second = st.columns(2)
    first.metric("Fraud probability", f"{probability:.1%}")
    second.metric("Legitimate probability", f"{result['legitimate_probability']:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    for warning in result["warnings"]:
        st.warning(warning)
    st.info("Probabilities are model scores from a class-weighted model trained on "
            "synthetic data. They are not real-world fraud risk. Educational use only.")


def analysis_page(data: pd.DataFrame) -> None:
    st.title("📊 Dataset Analysis")
    choice = st.selectbox("Show records", ["All", *ORDER])
    view = data if choice == "All" else data[data["Class"] == choice]
    st.write(f"{len(view):,} records")
    st.dataframe(view.drop(columns="Class"), hide_index=True)
    st.download_button("Download these records (CSV)",
                       view.drop(columns="Class").to_csv(index=False),
                       "transactions.csv", "text/csv")

    st.subheader("Fraud vs legitimate")
    left, _ = st.columns(2)
    with left:
        show(class_count_chart(data))

    st.subheader("Transaction amount analysis")
    left, right = st.columns(2)
    with left:
        figure, axis = plt.subplots(figsize=(6, 4))
        sns.histplot(data=data, x="Transaction_Amount", hue="Class", hue_order=ORDER,
                     palette=COLORS, log_scale=True, element="step", stat="density",
                     common_norm=False, ax=axis)
        axis.set_title("Amount distribution (log scale)")
        show(figure)
    with right:
        figure, axis = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=data, x="Class", y="Transaction_Amount", order=ORDER,
                    hue="Class", palette=COLORS, legend=False, ax=axis)
        axis.set_yscale("log")
        axis.set_title("Amount by class (log scale)")
        show(figure)
    st.dataframe(data.groupby("Class")["Transaction_Amount"]
                 .agg(["count", "mean", "median", "min", "max"]).round(2))

    st.subheader("Transaction type analysis")
    left, right = st.columns(2)
    with left:
        figure, axis = plt.subplots(figsize=(6, 4))
        sns.countplot(data=data, y="Transaction_Type", hue="Class", hue_order=ORDER,
                      palette=COLORS, ax=axis)
        axis.set_title("Transactions by type")
        show(figure)
    with right:
        show(fraud_rate_chart(data, "Transaction_Type", "Fraud rate by type"))


def performance_page() -> None:
    st.title("📈 Model Performance")
    try:
        bundle = get_model()
    except (OSError, RuntimeError) as error:
        st.error(str(error))
        return
    results = bundle["results"]
    names = list(results)
    st.success(f"Selected model: {bundle['model_name']}")
    st.write("Selection uses the average of fraud recall and F1-score from 5-fold "
             "cross-validation on the training data only. The test metrics below were "
             "not used to choose the model, so another model may score higher on them.")
    st.caption(f"Training rows: {bundle['train_rows']} | Test rows: "
               f"{bundle['test_rows']} (fraud: {bundle['test_fraud_rows']}) | "
               f"Decision threshold: {bundle['threshold']}")

    columns = METRIC_NAMES + ["CV Recall", "CV F1-score", "Selection Score"]
    table = pd.DataFrame({n: {m: results[n][m] for m in columns} for n in names}).T
    st.dataframe(table.round(3))

    figure, axis = plt.subplots(figsize=(10, 4))
    table[METRIC_NAMES].T.plot.bar(ax=axis, rot=0,
                                   color=["#2a78d6", "#eb6834", "#1baa7a"])
    axis.set_ylim(0, 1.2)
    axis.set_title("Test-set comparison")
    axis.legend(ncols=3, loc="upper center")
    show(figure)

    selected = st.selectbox("Model to inspect", names,
                            index=names.index(bundle["model_name"]))
    left, right = st.columns(2)
    with left:
        figure, axis = plt.subplots(figsize=(5, 4))
        sns.heatmap(np.array(results[selected]["confusion_matrix"]), annot=True,
                    fmt="d", cmap="Blues", cbar=False, xticklabels=ORDER,
                    yticklabels=ORDER, ax=axis)
        axis.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix")
        show(figure)
    with right:
        figure, axis = plt.subplots(figsize=(5, 4))
        for name in names:
            axis.plot(results[name]["roc_fpr"], results[name]["roc_tpr"],
                      label=f"{name} ({results[name]['ROC-AUC']:.3f})",
                      linewidth=3 if name == selected else 1.2)
        axis.plot([0, 1], [0, 1], "--", color="gray")
        axis.set(xlabel="False positive rate", ylabel="True positive rate",
                 title="ROC curve")
        axis.legend(fontsize=8)
        show(figure)
    st.subheader("Classification report")
    st.code(results[selected]["classification_report"], language="text")


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Dashboard", "Fraud Prediction",
                                      "Dataset Analysis", "Model Performance"])
    st.sidebar.info("Synthetic data. For educational purposes only.")
    try:
        data = get_data()
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    if page == "Dashboard":
        dashboard_page(data)
    elif page == "Fraud Prediction":
        prediction_page()
    elif page == "Dataset Analysis":
        analysis_page(data)
    else:
        performance_page()


if __name__ == "__main__":
    main()
