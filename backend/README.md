# Machine Learning Model Training & Prediction API

**Phase-1: Backend (FastAPI + Scikit-Learn)**

This project provides a complete backend system to:

* Upload datasets
* Preprocess data
* Train and evaluate multiple ML models
* Automatically select the best model
* Perform predictions on new data

---

## Tech Stack

* **Backend:** FastAPI
* **ML:** Scikit-Learn
* **Data Handling:** Pandas, NumPy
* **Model Storage:** Joblib
* **Language:** Python 3.10+

---

## Project Structure (Simplified)
backend/
│
├── app/
│   ├── api/
│   │   ├── dataset_api.py
│   │   ├── training_api.py
│   │   └── prediction_api.py
│   │
│   ├── core/
│   │   ├── preprocessing.py
│   │   ├── feature_selection.py
│   │   ├── model_training.py
│   │   ├── model_evaluation.py
│   │   └── model_selector.py
│   │
│   ├── schemas/
│   ├── utils/
│   └── config.py
│
├── data/
│   └── raw/
│
├── models/
└── main.py


## How to Run the Project

## bash
pip install -r requirements.txt
uvicorn app.main:app --reload


FastAPI will be available at:

http://127.0.0.1:8000

Swagger UI:'

http://127.0.0.1:8000/docs


## Dataset Upload API

### Endpoint
POST /dataset/upload

### Description
Uploads a CSV dataset to the server for training and prediction.

### Request (Multipart Form)
* **file**: CSV file

### Example (cURL)
```bash
curl -X POST "http://127.0.0.1:8000/dataset/upload" \
-F "file=@data.csv"
```

### Success Response
```json
{
  "status": "success",
  "file_name": "data_20260123_101530.csv",
  "uploaded_at": "2026-01-23T10:15:30"
}


### Train Models API
### Endpoint
POST /train
```

### Description
* Preprocesses dataset
* Applies feature selection
* Trains 6 ML algorithms
* Evaluates each model
* Automatically selects and saves the best model

### Models Trained
* Logistic Regression
* Decision Tree
* Random Forest
* Support Vector Machine (SVM)
* K-Nearest Neighbors (KNN)
* Naive Bayes

### Request Body (JSON)
```json
{
  "file_name": "data_20260123_101530.csv",
  "target_column": "label",
  "test_size": 0.2,
  "feature_selection_k": 10,
  "selection_metric": "f1_score"
}
```

### Success Response (Sample)
```json
{
  "status": "success",
  "dataset": "data_20260123_101530.csv",
  "target_column": "label",
  "evaluation_results": {
    "Random Forest": {
      "accuracy": 0.92,
      "precision": 0.91,
      "recall": 0.92,
      "f1_score": 0.91
    }
  },
  "best_model": {
    "best_model": "Random Forest",
    "best_score": 0.91,
    "model_file": "random_forest.pkl"
  }
}
```

---

##  Prediction API

### Endpoint
POST /predict

### Description
Uses the saved best model to predict outcomes on new/unseen data.

### Request Body (JSON)
```json
{
  "file_name": "data_20260123_101530.csv",
  "target_column": "label",
  "model_file": "random_forest.pkl",
  "return_proba": true
}
```

### Success Response
```json
{
  "status": "success",
  "model_file": "random_forest.pkl",
  "predictions": ["Yes", "No", "Yes"],
  "probabilities": [
    [0.1, 0.9],
    [0.8, 0.2],
    [0.2, 0.8]
  ]
}
```

## Evaluation Metrics Used

| Metric       | Description                           |
| ------------ | ------------------------------------- |
| Accuracy     | Overall correctness                   |
| Precision    | Controls false positives              |
| Recall       | Controls false negatives              |
| F1-Score     | Balance between precision & recall    |
| Weighted Avg | Handles multi-class & imbalanced data |



## Saved Artifacts

After training, the following are saved automatically:```
models/
├── scaler.pkl
├── selector.pkl
├── features.pkl
├── label_encoder.pkl
└── random_forest.pkl






