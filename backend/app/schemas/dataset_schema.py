from pydantic import BaseModel, Field
from datetime import datetime

class DatasetUploadResponse(BaseModel):
    status: str = Field(..., example="success")
    message: str = Field(..., example="Dataset uploaded successfully")
    file_name: str = Field(..., example="iris.csv")
    file_path: str = Field(..., example="backend/data/raw/iris.csv")
    uploaded_at: datetime = Field(default_factory=datetime.utcnow, example="2026-01-23T10:00:00Z")




    

# ---------------- Research Justification ---------------- #
# Aspect                     | Explanation
# ----------------------------|-------------------------------------
# Pydantic BaseModel          | Ensures consistent response validation
# Field with examples         | Auto-generates clear Swagger documentation
# uploaded_at timestamp       | Tracks when dataset was uploaded
# Predictable response format | Easier frontend integration
# Schema-based design         | Best practice for robust, research-grade APIs
