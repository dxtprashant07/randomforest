# src/evaluate_model.py
"""
Load saved model and evaluate on test dataset. Optionally generate SHAP and LIME explanations.
"""

import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.utils import ensure_dir, get_logger, save_figure

logger = get_logger(__name__)

REPORTS_DIR = "reports"
ensure_dir(REPORTS_DIR)

def evaluate_model(model_path: str, X_test=None, y_test=None, save_plots: bool = True):
    """
    Load model from model_path and evaluate on X_test/y_test.
    If X_test/y_test are None, function will attempt to exit gracefully.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    pipeline = joblib.load(model_path)
    logger.info(f"Loaded pipeline from {model_path}")

    if X_test is None or y_test is None:
        logger.warning("X_test or y_test not provided. Skipping evaluation.")
        return

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Accuracy on test: {acc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    if save_plots:
        fig_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
        save_figure(plt, fig_path)
        logger.info(f"Saved confusion matrix to {fig_path}")
    plt.show()

    return {"accuracy": acc, "y_pred": y_pred, "confusion_matrix": cm}

if __name__ == "__main__":
    # quick run: attempts to load default model and data
    try:
        from src.train_model import train_and_save_model
        pipe, X_test, y_test = train_and_save_model(sample=20000)  # if you want to run
        res = evaluate_model("models/random_forest_pipeline.joblib", X_test, y_test)
    except Exception as e:
        logger.error("Evaluation failed (no model/data): " + str(e))
        print("Run train_model first or provide model_path and test data.")
