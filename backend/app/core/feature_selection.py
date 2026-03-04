import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from typing import Tuple, Any
from app.utils.helpers import validate_k_value


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    method: str = "anova",
    k: int = 10
) -> Tuple[pd.DataFrame, pd.DataFrame, SelectKBest]:
    """
    Feature selection using statistical tests.

    - X_train, X_test : DataFrames
    - y_train         : Series
    - method          : 'anova' (default), 'chi2', or 'mutual_info'
    - k               : number of top features

    Returns:
    X_train_selected, X_test_selected, fitted SelectKBest object
    """

    # Ensure k is not larger than total features
    k = validate_k_value(k, X_train.shape[1])

    # chi2 requires non-negative features
    if method == "chi2":
        if np.any(X_train.values < 0):
            # Switch to ANOVA if negative values exist
            method = "anova"

    # Select the method
    if method == "chi2":
        selector = SelectKBest(score_func=chi2, k=k)
    elif method == "mutual_info":
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
    else:
        selector = SelectKBest(score_func=f_classif, k=k)

    # Fit selector on training data
    X_train_selected = selector.fit_transform(X_train.values, y_train)
    X_test_selected = selector.transform(X_test.values)

    # Convert back to DataFrame to retain feature names
    selected_columns = np.array(X_train.columns)[selector.get_support()]
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_columns, index=X_train.index)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_columns, index=X_test.index)

    return X_train_selected, X_test_selected, selector
