# src/data_preprocessing.py
"""
Load and preprocess the Covertype dataset.
Automatically handles cases where the dataset already includes column names.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_KAGGLE_PATH = "src/data/forest.csv"

def load_dataset(path: str = None, header: bool = True):
    """
    Load dataset from the given path.
    If header=True, assumes dataset already contains column names.
    """
    if path is None:
        path = DEFAULT_KAGGLE_PATH

    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Dataset not found at {path}. Please check your path.")

    if header:
        # Read with header line already present
        df = pd.read_csv(path)
    else:
        # If file has no header, fallback (rarely needed)
        df = pd.read_csv(path, header=None)

    print(f"✅ Dataset loaded successfully: {df.shape[0]} rows × {df.shape[1]} columns")
    return df

def preprocess_dataframe(df: pd.DataFrame):
    """
    Minimal preprocessing: ensure target column exists and is numeric.
    Adjust this based on your dataset's target column name.
    """
    df = df.copy()

    # Detect target column (usually 'Cover_Type' or similar)
    target_col_candidates = [c for c in df.columns if "cover" in c.lower()]
    if not target_col_candidates:
        raise KeyError("❌ Could not find target column. Please verify your dataset's column names.")
    
    target_col = target_col_candidates[0]
    print(f"🎯 Target column detected: {target_col}")

    # Convert target to int
    df[target_col] = df[target_col].astype(int)

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def load_and_split(path: str = None, test_size: float = 0.2, random_state: int = 42, sample: int = None):
    """
    Load, preprocess, and split the dataset into train/test sets.
    """
    df = load_dataset(path, header=True)

    if sample is not None:
        df = df.sample(n=sample, random_state=random_state).reset_index(drop=True)
        print(f"📉 Using a random sample of {sample} rows for faster testing.")

    X, y = preprocess_dataframe(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    print(f"✅ Data split: Train = {X_train.shape}, Test = {X_test.shape}")
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Quick standalone test
    try:
        X_train, X_test, y_train, y_test = load_and_split()
        print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
    except Exception as e:
        print("Error:", e)
