import traceback
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
import os
import joblib
from typing import Dict
import threading

from app.config import RAW_DATA_PATH, MODELS_PATH
from app.schemas.train_schema import TrainRequest, TrainResponse
from app.core.preprocessing import load_dataset, preprocess_data
from app.core.feature_selection import select_features
from app.core.model_training import train_model
from app.core.model_evaluation import evaluate_all_models
from app.core.model_selector import select_best_model

# Thread-safe training status dictionary
TRAINING_STATUS: Dict[str, Dict] = {}
status_lock = threading.Lock()

SUPPORTED_MODELS = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "SVM",
    "KNN",
    "Naive Bayes"
]

router = APIRouter()


def run_training_pipeline(payload: TrainRequest):
    dataset_key = payload.file_name
    with status_lock:
        TRAINING_STATUS[dataset_key] = {"status": "in_progress", "best_model": None, "metrics": {}}

    try:
        print(f"[Training Started] Dataset: {payload.file_name}")
        file_path = os.path.join(RAW_DATA_PATH, payload.file_name)
        df = load_dataset(file_path)

        # -----------------------------
        # Preprocess
        # -----------------------------
        X_train, X_test, y_train, y_test, scaler, label_encoder, feature_columns = preprocess_data(
            df=df,
            target_column=payload.target_column,
            test_size=payload.test_size
        )

        # -----------------------------
        # Feature selection
        # -----------------------------
        selector = None
        if payload.feature_selection_k:
            safe_k = min(payload.feature_selection_k, X_train.shape[1])
            X_train_fs, X_test_fs, selector = select_features(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                k=safe_k,
                method="anova"
            )
        else:
            X_train_fs, X_test_fs = X_train, X_test

        # -----------------------------
        # Train models
        # -----------------------------
        algorithms_to_train = payload.selected_algorithms or SUPPORTED_MODELS
        models: Dict[str, any] = {}
        for model_name in algorithms_to_train:
            models[model_name] = train_model(model_name, X_train_fs, y_train)

        # -----------------------------
        # Evaluate models
        # -----------------------------
        evaluation_results = evaluate_all_models(models, X_test_fs, y_test)

        # -----------------------------
        # Select best model
        # -----------------------------
        best_model_info = select_best_model(evaluation_results, payload.selection_metric or "accuracy")

        # -----------------------------
        # Save artifacts (model-specific)
        # -----------------------------
        os.makedirs(MODELS_PATH, exist_ok=True)

        for model_name, model in models.items():
            safe_name = model_name.lower().replace(" ", "_")

            # Save trained model
            model_file = os.path.join(MODELS_PATH, f"{safe_name}.pkl")
            joblib.dump(model, model_file)

            # Save model-specific metadata
            joblib.dump(feature_columns, os.path.join(MODELS_PATH, f"{safe_name}_features.pkl"))
            if scaler:
                joblib.dump(scaler, os.path.join(MODELS_PATH, f"{safe_name}_scaler.pkl"))
            if selector:
                joblib.dump(selector, os.path.join(MODELS_PATH, f"{safe_name}_selector.pkl"))
            if label_encoder:
                joblib.dump(label_encoder, os.path.join(MODELS_PATH, f"{safe_name}_encoder.pkl"))

            # Save problem type
            problem_type = "classification" if len(df[payload.target_column].unique()) <= 20 else "regression"
            joblib.dump(problem_type, os.path.join(MODELS_PATH, f"{safe_name}_problem_type.pkl"))

        # Update best model info
        best_model_name = best_model_info["best_model"]
        best_model_file = os.path.join(MODELS_PATH, f"{best_model_name.lower().replace(' ', '_')}.pkl")
        best_model_info["model_file"] = best_model_file

        with status_lock:
            TRAINING_STATUS[dataset_key] = {
                "status": "completed",
                "best_model": best_model_name,
                "best_model_file": best_model_file,
                "metrics": evaluation_results
            }

        print(f"[Training Completed] Best model: {best_model_name}")

    except Exception as e:
        error_msg = traceback.format_exc()
        print(error_msg)

        with status_lock:
            TRAINING_STATUS[dataset_key] = {
                "status": "failed",
                "error": error_msg
            }


# -----------------------------
# Train API Endpoint
# -----------------------------
@router.post("/train")
def train_models(payload: TrainRequest):

    file_path = os.path.join(RAW_DATA_PATH, payload.file_name)

    # -----------------------------
    # File validation
    # -----------------------------
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = load_dataset(file_path)

    # -----------------------------
    # Target validation
    # -----------------------------
    if payload.target_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Target column '{payload.target_column}' not found"
        )

    if len(df) < 20:
        raise HTTPException(
            status_code=400,
            detail="Dataset too small for training (minimum 20 rows required)"
        )

    target_series = df[payload.target_column]

    # Must have at least 2 classes
    if target_series.nunique() < 2:
        raise HTTPException(
            status_code=400,
            detail="Target column must have at least 2 unique values"
        )

    # Reject ID-like columns
    if target_series.nunique() == len(df):
        raise HTTPException(
            status_code=400,
            detail="Selected target appears to be an ID column (all values unique)"
        )

    # Reject high cardinality categorical targets
    if target_series.dtype == "object" and target_series.nunique() > 20:
        raise HTTPException(
            status_code=400,
            detail="Target column has too many unique categories"
        )

    # Reject too many missing values
    if target_series.isnull().mean() > 0.3:
        raise HTTPException(
            status_code=400,
            detail="Target column has more than 30% missing values"
        )

    try:
        run_training_pipeline(payload)

        with status_lock:
            status = TRAINING_STATUS.get(payload.file_name)

        return status

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



# -----------------------------
# Training status API
# -----------------------------
@router.get("/training_status/{dataset_name}")
def training_status(dataset_name: str):
    with status_lock:
        status = TRAINING_STATUS.get(dataset_name)
    if not status:
        raise HTTPException(status_code=404, detail="Training not found for this dataset")
    return status


# -----------------------------
# Download model API
# -----------------------------
@router.get("/download_model/{dataset_name}")
def download_model(dataset_name: str):
    """
    Download the trained best model for the given dataset.
    """
    with status_lock:
        status = TRAINING_STATUS.get(dataset_name)

    if not status:
        raise HTTPException(status_code=404, detail="Training not found for this dataset")
    if status.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Training not completed yet")

    model_file = status.get("best_model_file")
    if not os.path.exists(model_file):
        raise HTTPException(status_code=404, detail="Model file not found")

    return FileResponse(path=model_file, filename=os.path.basename(model_file), media_type='application/octet-stream')


# -----------------------------
# Best model metrics API
# -----------------------------
@router.get("/best_model_metrics/{dataset_name}")
def best_model_metrics(dataset_name: str):
    """
    Return evaluation metrics of the best model for the given dataset.
    """
    with status_lock:
        status = TRAINING_STATUS.get(dataset_name)

    if not status:
        raise HTTPException(status_code=404, detail="Training not found for this dataset")
    if status.get("status") != "completed":
        raise HTTPException(status_code=400, detail="Training not completed yet")

    metrics = status.get("metrics")
    best_model = status.get("best_model")
    return JSONResponse({"best_model": best_model, "metrics": metrics})
