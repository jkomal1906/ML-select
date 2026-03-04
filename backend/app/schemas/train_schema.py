from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from datetime import datetime


# -------------------- TRAIN REQUEST -------------------- #
class TrainRequest(BaseModel):
    file_name: str
    target_column: str

    test_size: float = Field(default=0.2, ge=0.1, le=0.5)

    feature_selection_k: Optional[int] = Field(default=None, ge=1)

    selection_metric: str = Field(default="accuracy")

    # REQUIRED FOR FRONTEND
    selected_algorithms: Optional[List[str]] = None


# -------------------- TRAIN RESPONSE -------------------- #
class TrainResponse(BaseModel):
    status: str

    # Name of best model (string)
    best_model: str

    # Saved model path
    best_model_file: str

    # Metrics for all models
    metrics: Dict[str, Dict[str, float]]

    # Timestamp
    trained_at: datetime = Field(default_factory=datetime.utcnow)