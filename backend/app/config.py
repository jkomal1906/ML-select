import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_PATH = os.path.join(BASE_DIR, "..", "data", "raw")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed")

MODELS_PATH = os.path.join(BASE_DIR, "..", "models")

ALLOWED_EXTENSIONS = ["csv"]
