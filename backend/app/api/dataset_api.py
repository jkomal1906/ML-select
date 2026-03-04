import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException
import os
import shutil
import re
import time
from datetime import datetime

from app.config import RAW_DATA_PATH, ALLOWED_EXTENSIONS
from app.schemas.dataset_schema import DatasetUploadResponse
from app.utils.helpers import allowed_file, ensure_directory_exists

router = APIRouter()


# ------------------------
# List uploaded datasets
# ------------------------
@router.get("/list")
def list_datasets():
    """
    Returns list of ONLY original uploaded datasets.
    Excludes prediction output files.
    """
    if not os.path.exists(RAW_DATA_PATH):
        return {"datasets": []}

    try:
        files = [
            f for f in os.listdir(RAW_DATA_PATH)
            if (
                f.lower().endswith(tuple(ALLOWED_EXTENSIONS))
                and not f.lower().startswith("predictions_")   
            )
        ]

        # Sort latest first (timestamp prefix)
        files.sort(reverse=True)

        return {"datasets": files}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list datasets: {str(e)}"
        )


# ------------------------
# Upload a dataset
# ------------------------
@router.post("/upload", response_model=DatasetUploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    try:
        if not allowed_file(file.filename, ALLOWED_EXTENSIONS):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {ALLOWED_EXTENSIONS}"
            )

        sanitized_filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename)

        timestamp = int(time.time())
        final_filename = f"{timestamp}_{sanitized_filename}"

        ensure_directory_exists(RAW_DATA_PATH)

        file_path = os.path.join(RAW_DATA_PATH, final_filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        return {
            "status": "success",
            "message": "Dataset uploaded successfully",
            "file_name": final_filename,
            "file_path": os.path.join("data", "raw", final_filename),
            "uploaded_at": datetime.utcnow()
        }

    finally:
        await file.close()


# ---------------------------
# Get columns of dataset
# ---------------------------
@router.get("/columns")
def get_columns(file_name: str):
    file_path = os.path.join(RAW_DATA_PATH, file_name)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    #Extra safety: block prediction files from being used
    if file_name.lower().startswith("predictions_"):
        raise HTTPException(status_code=400, detail="Invalid dataset")

    try:
        df = pd.read_csv(file_path)
        return {"columns": df.columns.tolist()}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read dataset: {str(e)}"
        )
