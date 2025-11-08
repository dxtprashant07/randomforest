# main.py
"""
Main entry point for Covertype ML Project.
Runs the full ML workflow:
1️⃣ Load and preprocess data
2️⃣ Train the model
3️⃣ Evaluate performance
4️⃣ Explain predictions using SHAP and LIME
"""

import os
import numpy as np
from src.train_model import train_and_save_model
from src.evaluate_model import evaluate_model
from src.utils import get_logger, ensure_dir
from src.explainability import explain_with_shap, explain_with_lime

logger = get_logger("main")

def run_full_pipeline(model_type: str = "random_forest", sample: int = None):
    """
    Runs the complete ML workflow:
    - Data loading & preprocessing
    - Model training & saving
    - Model evaluation
    - Explainability (SHAP + LIME)
    """
    logger.info(f"🚀 Starting full pipeline (model_type={model_type})")

    # Ensure folders exist
    ensure_dir("models")
    ensure_dir("reports")

    # ================================
    # 1️⃣ TRAIN MODEL
    # ================================
    pipeline, X_test, y_test = train_and_save_model(model_type=model_type, sample=sample)

    model_path = os.path.join("models", f"{model_type}_pipeline.joblib")

    # ================================
    # 2️⃣ EVALUATE MODEL
    # ================================
    logger.info("📊 Evaluating model performance...")
    metrics = evaluate_model(model_path, X_test, y_test)
    acc = metrics["accuracy"]
    logger.info(f"✅ Evaluation complete. Test Accuracy: {acc:.4f}")

    # ================================
    # 3️⃣ EXPLAINABILITY - SHAP
    # ================================
    try:
        logger.info("🧠 Generating SHAP explanation...")
        # Use a small subset for speed
        X_shap = X_test.sample(min(500, len(X_test)), random_state=42)
        explain_with_shap(pipeline, X_shap, model_type=model_type)
        logger.info("✅ SHAP explanation generated.")
    except Exception as e:
        logger.error(f"⚠️ SHAP explanation failed: {e}")

    # ================================
    # 4️⃣ EXPLAINABILITY - LIME
    # ================================
    try:
        logger.info("💡 Generating LIME explanation for one instance...")
        explain_with_lime(pipeline, X_test, X_test, y_test, sample_index=5)
        logger.info("✅ LIME explanation generated.")
    except Exception as e:
        logger.error(f"⚠️ LIME explanation failed: {e}")

    logger.info("🎯 Full pipeline completed successfully.")
    print("\n✅ All steps finished! Check logs, reports, and SHAP/LIME outputs.\n")

if __name__ == "__main__":
    # For faster testing, you can use sample=20000
    run_full_pipeline(model_type="random_forest", sample=None)
