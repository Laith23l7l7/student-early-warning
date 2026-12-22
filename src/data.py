"""Load the data and create the fixed, stratified train/test split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import COLUMNS, RAW_CSV, SEED, TEST_SIZE


def load_data():
    """Return (X, y). y = 1 for Dropout, 0 for Graduate or still Enrolled."""
    df = pd.read_csv(RAW_CSV, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    y = (df.pop("Target") == "Dropout").astype(int).rename("dropout")
    X = df.rename(columns={old: new for old, (new, _) in COLUMNS.items()})
    return X, y


def load_split():
    """Return X_train, X_test, y_train, y_test. Always the same rows (fixed seed)."""
    X, y = load_data()
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def load_train():
    """Training part only. Every experiment uses this, so the test set stays untouched."""
    X_train, _, y_train, _ = load_split()
    return X_train, y_train
