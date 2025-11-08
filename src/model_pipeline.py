# src/model_pipeline.py
"""
Builds ML pipelines for the project.
Supported model types: "random_forest", "adaboost"
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

def build_model_pipeline(model_type: str = "random_forest", random_state: int = 42):
    """
    Returns an sklearn Pipeline with scaler + estimator.
    model_type can be "random_forest" or "adaboost".
    """
    model_type = model_type.lower()

    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=200,
            oob_score=True,
            n_jobs=-1,
            random_state=random_state
        )
    elif model_type == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        base = DecisionTreeClassifier(max_depth=1, random_state=random_state)
        model = AdaBoostClassifier(
            estimator=base,
            n_estimators=100,
            learning_rate=0.5,
            random_state=random_state
        )
    else:
        raise ValueError("model_type must be 'random_forest' or 'adaboost'")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])
    return pipeline

if __name__ == "__main__":
    p = build_model_pipeline()
    print("Pipeline constructed:", p)
