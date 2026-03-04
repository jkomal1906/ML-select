"""
Utility helper functions for ML-Select

This module contains reusable helper functions used across:
- dataset upload
- training
- prediction
- file handling

Keeping helpers here improves:
- code reusability
- readability
- research reproducibility
"""

import os
from typing import List


def allowed_file(filename: str, allowed_extensions: List[str]) -> bool:
    """
    Check if uploaded file has an allowed extension
    """
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in allowed_extensions


def ensure_directory_exists(path: str) -> None:
    """
    Create directory if it does not exist
    """
    os.makedirs(path, exist_ok=True)


def get_file_path(base_dir: str, filename: str) -> str:
    """
    Safely construct file path
    """
    return os.path.join(base_dir, filename)


def file_exists(path: str) -> bool:
    """
    Check whether a file exists
    """
    return os.path.exists(path)


def list_files(directory: str, extension: str = None) -> List[str]:
    """
    List files in a directory (optionally filtered by extension)
    """
    if not os.path.exists(directory):
        return []

    files = os.listdir(directory)
    if extension:
        return [f for f in files if f.endswith(extension)]
    return files


def validate_k_value(k: int, num_features: int) -> int:
    """
    Ensure feature selection k is valid
    """
    if k <= 0:
        raise ValueError("k must be greater than 0")
    return min(k, num_features)
