"""K-Nearest Neighbours for binary labels (0/1), written with NumPy only."""
import numpy as np


class KNNScratch:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        # KNN does not learn weights: it only remembers the training data.
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=int)
        if not 1 <= self.k <= len(self.X):
            raise ValueError("k must be between 1 and the number of training rows")
        return self

    def distances(self, X):
        """Euclidean distances, shape (n_new, n_train).

        Uses ||a-b||^2 = ||a||^2 - 2ab + ||b||^2 to avoid a slow Python loop.
        """
        X = np.asarray(X, dtype=float)
        squared = (X**2).sum(axis=1)[:, None] - 2 * X @ self.X.T + (self.X**2).sum(axis=1)
        return np.sqrt(np.maximum(squared, 0))  # rounding can give tiny negatives

    def kneighbors(self, X):
        """Indices of the k closest training rows (ties: earlier row first)."""
        return np.argsort(self.distances(X), axis=1, kind="stable")[:, : self.k]

    def predict_proba(self, X):
        """Score = fraction of the k neighbours that have label 1."""
        p1 = self.y[self.kneighbors(X)].mean(axis=1)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
