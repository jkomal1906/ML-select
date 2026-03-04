"""
Model Selector Module
---------------------
This module:
1. Compares evaluation metrics
2. Selects the best performing model
3. Returns model name and score
"""

from typing import Dict, Any


ALLOWED_METRICS = ["accuracy", "precision", "recall", "f1_score"]


def select_best_model(
    evaluation_results: Dict[str, Dict[str, float]],
    metric: str = "accuracy"
) -> Dict[str, Any]:
    """
    Select the best model based on a given evaluation metric.

    Parameters:
    - evaluation_results : Dict of {model_name: {metric_name: score}}
    - metric             : Metric to select the best model

    Returns:
    - Dict containing best_model, metric, and score
    """

    if not evaluation_results:
        return {
            "best_model": None,
            "metric": metric,
            "score": None
        }

    # Validate metric
    if metric not in ALLOWED_METRICS:
        metric = "accuracy"  # fallback default

    best_model_name = None
    best_score = -1.0

    for model_name, metrics in evaluation_results.items():

        score = metrics.get(metric)

        if score is None:
            continue

        if score > best_score:
            best_score = score
            best_model_name = model_name

    return {
        "best_model": best_model_name,
        "metric": metric,
        "score": float(best_score)
    }


# ---------------- Research Justification ----------------
# Aspect                   | Reason
# -------------------------|--------------------------
# Metric-based selection   | Objective comparison of models
# Configurable metric      | Supports experiments with different evaluation metrics
# Validation added         | Prevents runtime errors
# JSON-safe return         | Ensures FastAPI compatibility
