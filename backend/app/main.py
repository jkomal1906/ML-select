from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.config import RAW_DATA_PATH


from app.api.dataset_api import router as dataset_router
from app.api.training_api import router as training_router
from app.api.prediction_api import router as prediction_router


app = FastAPI(
    title="ML-Select API",
    description="Backend API for dataset upload, model training, comparison, and prediction",
    version="1.0.0"
)

# 🔥 TEMPORARY: Allow all origins to eliminate CORS errors
# After project is complete, you can restrict this again
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # 🔥 Important for debugging
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(dataset_router, prefix="/dataset", tags=["Dataset"])
app.include_router(training_router, prefix="/train", tags=["Training"])
app.include_router(prediction_router, prefix="/predict", tags=["Prediction"])


# Serve raw CSV files for download
app.mount("/data_Raw", StaticFiles(directory=RAW_DATA_PATH), name="data_raw")


@app.get("/")
def root():
    return {
        "status": "success",
        "message": "ML-Select Backend is running smoothly."
    }
