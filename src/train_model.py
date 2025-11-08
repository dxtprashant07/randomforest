# src/train_model.py
"""
Train the pipeline and save trained model into models/ directory.
"""

import os
import joblib
from sklearn.metrics import accuracy_score
from src.data_preprocessing import load_and_split
from src.model_pipeline import build_model_pipeline
from src.utils import ensure_dir, get_logger

MODELS_DIR = "models"

logger = get_logger(__name__)

def train_and_save_model(model_type: str = "random_forest",
                         save_path: str = None,
                         data_path: str = None,
                         sample: int = None):
    """
    Train pipeline on training data and save the pipeline object.
    Returns (pipeline, X_test, y_test)
    """
    ensure_dir(MODELS_DIR)
    logger.info("Loading data...")
    X_train, X_test, y_train, y_test = load_and_split(path=data_path, sample=sample)

    logger.info(f"Building pipeline for model_type={model_type}")
    pipeline = build_model_pipeline(model_type)

    logger.info("Training pipeline...")
    pipeline.fit(X_train, y_train)

    # Evaluate on test for quick feedback
    logger.info("Predicting on test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Test Accuracy: {acc:.4f}")

    if save_path is None:
        save_path = os.path.join(MODELS_DIR, f"{model_type}_pipeline.joblib")
    joblib.dump(pipeline, save_path)
    logger.info(f"Saved trained pipeline to: {save_path}")

    return pipeline, X_test, y_test

if __name__ == "__main__":
    pipeline, X_test, y_test = train_and_save_model()
    print("Done. Model saved.")
