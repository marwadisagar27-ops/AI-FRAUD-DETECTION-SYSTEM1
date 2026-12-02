"""Train, compare and save the fraud detection models.

Run from the project folder:  python src/train_model.py
"""
import joblib
import matplotlib
matplotlib.use("Agg")  # draw charts without a display
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import (DOCS_DIR, FEATURES, MODEL_PATH, NUMERIC_FEATURES,
                                RANDOM_STATE, build_preprocessor, load_dataset,
                                split_data)

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]


def build_models() -> dict:
    """Return one complete preprocessing + classifier pipeline per algorithm.

    class_weight='balanced' makes mistakes on the rare fraud class cost more.
    """
    classifiers = {
        "Logistic Regression": (LogisticRegression(
            max_iter=2000, class_weight="balanced"), True),
        "Decision Tree": (DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=15, class_weight="balanced",
            random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=8,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), False),
    }
    return {name: Pipeline([("preprocessor", build_preprocessor(scale)),
                            ("classifier", model)])
            for name, (model, scale) in classifiers.items()}


def train_and_evaluate(data):
    """Select a model by cross-validation, then report held-out test results."""
    x_train, x_test, y_train, y_test = split_data(data)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, pipelines = {}, {}

    for name, pipeline in build_models().items():
        # Selection uses ONLY training data, so the test set stays unseen.
        scores = cross_validate(pipeline, x_train, y_train, cv=folds,
                                scoring=["recall", "f1"])
        cv_recall = float(scores["test_recall"].mean())
        cv_f1 = float(scores["test_f1"].mean())

        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        probability = pipeline.predict_proba(x_test)[:, 1]
        false_pos, true_pos, _ = roc_curve(y_test, probability)
        results[name] = {
            "Accuracy": float(accuracy_score(y_test, predicted)),
            "Precision": float(precision_score(y_test, predicted, zero_division=0)),
            "Recall": float(recall_score(y_test, predicted)),
            "F1-score": float(f1_score(y_test, predicted)),
            "ROC-AUC": float(roc_auc_score(y_test, probability)),
            "CV Recall": cv_recall,
            "CV F1-score": cv_f1,
            "Selection Score": (cv_recall + cv_f1) / 2,
            "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
            "classification_report": classification_report(
                y_test, predicted, target_names=["Legitimate", "Fraud"],
                zero_division=0),
            "roc_fpr": false_pos.tolist(),
            "roc_tpr": true_pos.tolist(),
        }
        pipelines[name] = pipeline

    best_name = max(results, key=lambda n: results[n]["Selection Score"])
    bundle = {
        "pipeline": pipelines[best_name],  # preprocessing + model saved together
        "model_name": best_name,
        "features": list(FEATURES),
        "threshold": 0.5,
        "results": results,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "test_fraud_rows": int(y_test.sum()),
        "numeric_ranges": {c: (float(x_train[c].min()), float(x_train[c].max()))
                           for c in NUMERIC_FEATURES},
        "sklearn_version": sklearn.__version__,
    }
    return bundle


def save_charts(bundle: dict) -> None:
    """Save the model comparison, confusion matrix and ROC charts as PNG files."""
    DOCS_DIR.mkdir(exist_ok=True)
    results, names = bundle["results"], list(bundle["results"])
    colors = ["#2a78d6", "#eb6834", "#1baa7a"]

    fig, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(METRIC_NAMES))
    for index, name in enumerate(names):
        bars = axis.bar(positions + (index - 1) * 0.27,
                        [results[name][m] for m in METRIC_NAMES], 0.25,
                        label=name, color=colors[index])
        axis.bar_label(bars, fmt="%.2f", fontsize=8)
    axis.set_xticks(positions, METRIC_NAMES)
    axis.set_ylim(0, 1.15)
    axis.set_title("Model performance on the test set")
    axis.legend(loc="upper center", ncols=3, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "model_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for axis, name in zip(axes, names):
        matrix = np.array(results[name]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        for (row, col), value in np.ndenumerate(matrix):
            axis.text(col, row, str(value), ha="center", va="center", fontsize=14,
                      color="white" if value > matrix.max() / 2 else "black")
        axis.set_xticks([0, 1], ["Legit", "Fraud"])
        axis.set_yticks([0, 1], ["Legit", "Fraud"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(name)
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 5))
    for color, name in zip(colors, names):
        axis.plot(results[name]["roc_fpr"], results[name]["roc_tpr"], color=color,
                  label=f"{name} (AUC {results[name]['ROC-AUC']:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Random guess")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title="ROC curves (test set)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "roc_curve.png", dpi=180)
    plt.close(fig)


def main() -> None:
    bundle = train_and_evaluate(load_dataset())
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    save_charts(bundle)

    report_lines = []
    for name, result in bundle["results"].items():
        report_lines.append(f"\n=== {name} ===")
        report_lines.append(" | ".join(f"{m}: {result[m]:.3f}" for m in METRIC_NAMES))
        report_lines.append(f"CV Recall: {result['CV Recall']:.3f} | "
                            f"CV F1: {result['CV F1-score']:.3f} | "
                            f"Selection score: {result['Selection Score']:.3f}")
        report_lines.append(f"Confusion matrix [[TN, FP], [FN, TP]]: "
                            f"{result['confusion_matrix']}")
        report_lines.append(result["classification_report"])
    report_lines.append(f"Best model: {bundle['model_name']}")
    text = "\n".join(report_lines)
    (DOCS_DIR / "classification_reports.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
