from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

class PredictionRequest(BaseModel):
    file_name: str = Field(..., example="iris.csv")            # CSV in raw/
    model_file: str = Field(..., example="Random Forest.pkl") # Trained model file
    target_column: Optional[str] = Field(None, example="species")
    return_proba: bool = Field(False, example=True)           # Return probabilities if supported

class PredictionResponse(BaseModel):
    status: str = Field(..., example="success")
    model_file: str = Field(..., example="Random Forest.pkl")
    predictions: List = Field(..., example=["setosa", "versicolor", "virginica"])
    probabilities: Optional[List[List[float]]] = Field(None, example=[[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    predicted_at: datetime = Field(default_factory=datetime.utcnow, example="2026-01-23T12:00:00Z")


    

# ---------------- Research Justification ---------------- #
# Aspect                       | Explanation
# ------------------------------|-------------------------------------
# Pydantic BaseModel            | Ensures structured response validation
# Examples in Field             | Auto-generated Swagger docs
# Optional probabilities        | Works for classifiers supporting probability prediction
# predicted_at timestamp        | Tracks prediction time for reproducibility
# List type hints               | Explicit data types for research clarity
