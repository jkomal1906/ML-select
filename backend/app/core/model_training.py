"""
This file will: 
- Train all 6 ML algorithms
- Keep training logic centralized
- Allow training a single or multiple models
Algorithms covered:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SVM
5. KNN
6. Naive Bayes
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from typing import Dict, Any

# ---------------- Individual Model Training ---------------- #

def train_logistic_regression(X_train, y_train, **kwargs) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train, **kwargs) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, **kwargs) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=100, random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_svm(X_train, y_train, **kwargs) -> SVC:
    model = SVC(probability=True, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_knn(X_train, y_train, **kwargs) -> KNeighborsClassifier:
    model = KNeighborsClassifier(n_neighbors=5, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_naive_bayes(X_train, y_train, **kwargs) -> GaussianNB:
    model = GaussianNB(**kwargs)
    model.fit(X_train, y_train)
    return model

# ---------------- Train Single Model by Name ---------------- #

def train_model(model_name: str, X_train, y_train) -> Any:
    """
    Train a single model by name.
    """
    model_name = model_name.lower().strip()
    
    if model_name == "logistic regression":
        return train_logistic_regression(X_train, y_train)
    elif model_name == "decision tree":
        return train_decision_tree(X_train, y_train)
    elif model_name == "random forest":
        return train_random_forest(X_train, y_train)
    elif model_name == "svm":
        return train_svm(X_train, y_train)
    elif model_name == "knn":
        return train_knn(X_train, y_train)
    elif model_name == "naive bayes":
        return train_naive_bayes(X_train, y_train)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

# ---------------- Train All Models ---------------- #

def train_all_models(X_train, y_train) -> Dict[str, Any]:
    """
    Train all ML models and return them in a dictionary.
    """
    models = {
        "Logistic Regression": train_logistic_regression(X_train, y_train),
        "Decision Tree": train_decision_tree(X_train, y_train),
        "Random Forest": train_random_forest(X_train, y_train),
        "SVM": train_svm(X_train, y_train),
        "KNN": train_knn(X_train, y_train),
        "Naive Bayes": train_naive_bayes(X_train, y_train),
    }
    return models

# ---------------- Research Justification ---------------- #
# Aspect                     | Why it’s strong
# ---------------------------|-----------------------------
# One function per model      | Clear comparison for research
# Same dataset for all        | Fair benchmarking of models
# Dictionary return           | Easy loop for evaluation
# Default hyperparameters     | Baseline setup, easy to reproduce
# Extensible                  | Hyperparameters can be tuned later
