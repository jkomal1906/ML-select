# ML-Select
ML-Select: Intelligent Machine Learning Model Selection System

# Project Overview

ML-Select is an intelligent Machine Learning Model Selection system designed to automatically train, evaluate, and compare multiple supervised learning algorithms on a given dataset and select the best performing model based on accuracy and evaluation metrics.
The system is built using FastAPI for backend API development and supports dataset upload, automated model training, prediction generation, and performance comparison.
This project was developed as part of MSc Computer Science Final Year Research to address the challenge of selecting the most appropriate ML algorithm for structured classification datasets.

# Research Objective

The primary objective of this research is:
To design an automated system that compares multiple supervised ML algorithms.
To reduce manual effort in model selection.
To improve prediction accuracy by selecting the optimal model.
To provide a practical API-based ML solution deployable in real-world applications.
The system evaluates models using structured preprocessing techniques and performance metrics to determine the best classifier.

# Algorithms Used

The system compares the following supervised learning algorithms:
Logistic Regression,
Decision Tree,
Random Forest,
Support Vector Machine (SVM),
K-Nearest Neighbors (KNN),
Naïve Bayes.

The model with the highest evaluation score (accuracy) is selected automatically.

# Tech Stack
* Backend:
Python,
FastAPI,
Scikit-learn,
Pandas,
NumPy,
Uvicorn.

* Frontend:
HTML,
CSS,
JavaScript,
Bootstrap.

* Tools:
VS Code,
Git & GitHub.

# Key Features

Dataset Upload API
Automated Model Training
Model Accuracy Comparison
Best Model Selection
Prediction API
Web-based User Interface
Structured Data Preprocessing

# API Endpoints
**1️.** Dataset Upload API
Uploads CSV dataset for training.
Endpoint:
POST /upload-dataset

**2.** Train Models API
Trains all supported algorithms and compares performance.
Endpoint:
POST /train

**3️.** Prediction API
Generates predictions using the best selected model.
Endpoint:
POST /predict

**4.** List Uploaded Datasets
Returns list of uploaded datasets.
Endpoint:
GET /list

# How to Run the Project Locally (Backend + Frontend)
**Step 1:** Clone the Repository
git clone https://github.com/jkomal1906/ML-Select.git
cd ML-Select

# BACKEND SETUP (FastAPI)
**Step 2:** Navigate to Backend Folder

If your structure is like:
ML-Select/
   backend/
   frontend/

Then run:
cd backend

**Step 3:** Create Virtual Environment
python -m venv venv

**Step 4:** Activate Virtual Environment
  Windows:
venv\Scripts\activate
  Mac/Linux:
source venv/bin/activate

**Step 5:** Install Dependencies
pip install -r requirements.txt

**Step 6:** Run FastAPI Server
uvicorn main:app --reload

Server will start at: http://127.0.0.1:8000
Swagger API Documentation: http://127.0.0.1:8000/docs
Keep this terminal running.

**FRONTEND SETUP**

Now open a new terminal.
**Step 7:** Navigate to Frontend Folder
cd ML-Select/frontend

**Step 8:** Run Frontend
Open index.html
Right click
Click Open with Live Server
Frontend will open at: http://127.0.0.1:5500

If Live Server not installed:
python -m http.server 5500

Then open:
http://127.0.0.1:5500

Important: Backend Must Be Running

# Make sure:
Backend → running at http://127.0.0.1:8000
Frontend → running at http://127.0.0.1:5500

# Final Project Architecture
**User → Frontend (HTML/JS)
         ↓
     FastAPI Backend
         ↓
  ML Model Training & Prediction**
