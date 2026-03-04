# app/api/prediction_api.py
from fastapi import APIRouter, HTTPException, UploadFile, File, Body
from fastapi.responses import FileResponse
import pandas as pd
import joblib
import os
import time
import uuid

# Paths (adjust if needed)
from app.config import RAW_DATA_PATH, MODELS_PATH

router = APIRouter()

# --------------------------
# LIST DATASETS AND MODELS
# --------------------------
@router.get("/files")
def list_files():
    datasets = [f for f in os.listdir(RAW_DATA_PATH) if f.endswith(".csv")]
    models = [
        f for f in os.listdir(MODELS_PATH)
        if f.endswith(".pkl") and not f.endswith(("_features.pkl", "_scaler.pkl", "_encoder.pkl"))
    ]
    return {"datasets": datasets, "models": models}

# --------------------------
# UPLOAD NEW DATASET
# --------------------------
@router.post("/upload")
def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    
    os.makedirs(RAW_DATA_PATH, exist_ok=True)
    file_path = os.path.join(RAW_DATA_PATH, file.filename)
    
    with open(file_path, "wb") as f:
        f.write(file.file.read())
    
    return {"message": "File uploaded successfully", "file_name": file.filename}

# --------------------------
# PREDICTION
# --------------------------
# --------------------------
# PREDICTION
# --------------------------
@router.post("/run")
def predict(payload: dict = Body(...)):

    file_name = payload.get("file_name")
    model_name = payload.get("model_name")
    return_proba = payload.get("return_proba", False)
    download = payload.get("download", False)

    if not file_name or not model_name:
        raise HTTPException(status_code=400, detail="file_name and model_name are required")

    start_time = time.time()

    try:
        # Validate & Load Dataset
        file_path = os.path.join(RAW_DATA_PATH, file_name)
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="Dataset not found")

        df = pd.read_csv(file_path)
        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset is empty")

        # Load Model
        model_path = os.path.join(MODELS_PATH, model_name)
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail="Model not found")

        pipeline = joblib.load(model_path)
        base_name = os.path.splitext(model_name)[0]

        # Load Feature File
        feature_columns = None
        feature_file_path = os.path.join(MODELS_PATH, f"{base_name}_features.pkl")

        if os.path.exists(feature_file_path):
            feature_columns = joblib.load(feature_file_path)
        else:
            metadata_path = os.path.join(MODELS_PATH, f"{base_name}_metadata.pkl")
            if os.path.exists(metadata_path):
                metadata = joblib.load(metadata_path)
                feature_columns = metadata.get("feature_columns")
                target_column = metadata.get("target_column")
                if target_column and target_column in df.columns:
                    df = df.drop(columns=[target_column])

        if not feature_columns:
            raise HTTPException(status_code=500, detail="Feature file not found for this model")

        # Align Features
        missing_cols = set(feature_columns) - set(df.columns)
        for col in missing_cols:
            df[col] = 0

        df = df.reindex(columns=feature_columns, fill_value=0)

        # Make Predictions
        predictions = pipeline.predict(df)

        model_step = (
            pipeline.named_steps["model"]
            if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps
            else pipeline
        )

        is_classification = hasattr(model_step, "predict_proba")
        problem_type = "classification" if is_classification else "regression"

        # Probability Support
        probabilities = None

        if return_proba and is_classification:
            proba = pipeline.predict_proba(df)
            class_labels = model_step.classes_

            probabilities = []
            for row in proba:
                prob_dict = {}
                for cls, val in zip(class_labels, row):
                    prob_dict[str(cls)] = float(val)
                probabilities.append(prob_dict)

        
        # Latency
        latency_ms = round((time.time() - start_time) * 1000, 2)

        
        # Save Predictions CSV
        output_df = df.copy()
        output_df["Prediction"] = predictions

        output_filename = f"predictions_{uuid.uuid4().hex}.csv"
        output_path = os.path.join(RAW_DATA_PATH, output_filename)
        output_df.to_csv(output_path, index=False)

        # 9️Download Option
        if download:
            return FileResponse(
                path=output_path,
                media_type="text/csv",
                filename=output_filename
            )

        
        # SAFE JSON RESPONSE

        # Convert NumPy predictions safely
        safe_predictions = []
        for p in predictions[:10]:
            if hasattr(p, "item"):
                safe_predictions.append(p.item())
            else:
                safe_predictions.append(p)

        response = {
            "status": "success",
            "model_file": model_name,
            "problem_type": problem_type,
            "total_predictions": int(len(predictions)),
            "latency_ms": float(latency_ms),
            "download_file": output_filename,
            "sample_predictions": safe_predictions,
            "sample_probabilities": probabilities[:10] if probabilities else None
        }

        return response

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
