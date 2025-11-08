# src/explainability.py
"""
Generate SHAP and LIME explanations for trained models.
"""

import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import numpy as np

def explain_with_shap(pipeline, X_sample, model_type="random_forest"):
    """
    Compute SHAP values for a sample of test data and show summary plot.
    """
    model = pipeline.named_steps['model']
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    print(f"📊 SHAP Summary Plot for model: {model_type}")
    shap.summary_plot(shap_values[0], X_sample, show=True)

def explain_with_lime(pipeline, X_train, X_test, y_test, sample_index=0):
    """
    Generate a LIME explanation for one prediction.
    """
    instance = X_test.iloc[sample_index].values
    explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=[str(c) for c in sorted(y_test.unique())],
        mode='classification'
    )

    exp = explainer.explain_instance(
        data_row=instance,
        predict_fn=pipeline.predict_proba,
        num_features=10
    )

    print(f"🎯 True label: {y_test.iloc[sample_index]}")
    print(f"🔮 Predicted label: {pipeline.predict(instance.reshape(1, -1))[0]}")
    exp.show_in_notebook(show_table=True)
    # For non-notebook environment:
    print(exp.as_list())
