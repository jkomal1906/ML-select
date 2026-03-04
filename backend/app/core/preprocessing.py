import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, Optional, List

def load_dataset(file_path: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    return pd.read_csv(file_path)


def preprocess_data(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    scale: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Optional[StandardScaler], Optional[LabelEncoder], List[str]]:
    """
    Preprocess dataset: handle categorical features, scaling, train/test split.

    Returns:
    X_train, X_test, y_train, y_test, scaler, label_encoder, feature_columns
    """

    # Drop missing values
    if df.empty:
        raise ValueError("Dataset became empty after removing missing values")

    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    label_encoder = None
    if y.dtype == "object":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)

    # One-hot encode categorical features
    X = pd.get_dummies(X, drop_first=True)
    feature_columns = X.columns.tolist()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        # Fit on training data, transform both
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=feature_columns,
            index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=feature_columns,
            index=X_test.index
        )

    return X_train, X_test, y_train, y_test, scaler, label_encoder, feature_columns
