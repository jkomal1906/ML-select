"""
Model Evaluation Module
-----------------------
This file:
1. Evaluates trained ML models
2. Uses standard classification metrics
3. Returns results in a structured & comparable format
"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, Any
import pandas as pd


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluate a single trained model using standard classification metrics.
    """

    try:
        # Generate predictions
        y_pred = model.predict(X_test)

        # Calculate classification metrics
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(
                precision_score(
                    y_test, y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_test, y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),
            "f1_score": float(
                f1_score(
                    y_test, y_pred,
                    average="weighted",
                    zero_division=0
                )
            )
        }

        return metrics

    except Exception as e:
        # Prevent total crash if one model fails
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0
        }


def evaluate_all_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate multiple trained models and return
    results in a comparable structure.
    """

    results = {}

    for model_name, model in models.items():
        results[model_name] = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test
        )

    return results


# ---------------- Research Justification ----------------
# Metric       | Reason for Selection
# -------------|---------------------------------
# Accuracy     | Overall prediction correctness
# Precision    | Controls false positives
# Recall       | Controls false negatives
# F1-score     | Balance between precision & recall
# Weighted Avg | Handles class imbalance and multi-class data
