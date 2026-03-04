"""
Metrics utilities for ML-Select

This module provides:
- Standard classification metrics
- Optional probability-based metrics
- Centralized metric computation for fair model comparison
"""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from typing import Dict
import numpy as np


def calculate_classification_metrics(
    y_true,
    y_pred,
    average: str = "weighted"
) -> Dict[str, float]:
    """
    Calculate standard classification metrics
    """

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=average, zero_division=0)
    }


def calculate_confusion_matrix(y_true, y_pred) -> list:
    """
    Return confusion matrix as list (JSON serializable)
    """
    return confusion_matrix(y_true, y_pred).tolist()


def calculate_classification_report(
    y_true,
    y_pred,
    average: str = "weighted"
) -> Dict:
    """
    Detailed classification report
    """
    return classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )


def supports_probability(model) -> bool:
    """
    Check whether model supports probability prediction
    """
    return hasattr(model, "predict_proba")


def calculate_probabilities(model, X):
    """
    Safely calculate prediction probabilities
    """
    if supports_probability(model):
        return model.predict_proba(X).tolist()
    return None
