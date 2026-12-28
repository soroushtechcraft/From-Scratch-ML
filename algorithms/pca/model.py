"""Principal Component Analysis via SVD."""
from __future__ import annotations

import numpy as np


class PCA:
    """
    Principal Component Analysis using Singular Value Decomposition.

    Parameters
    ----------
    n_components : int | None
        Number of components to keep. If None, keep all.
    """

    def __init__(self, n_components: int | None = None) -> None:
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be positive")
        self.n_components = n_components
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCA":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        # economy SVD
        _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

        n = X.shape[0]
        explained_variance = (S ** 2) / (n - 1)
        total = explained_variance.sum()

        k = self.n_components or len(S)
        k = min(k, len(S))

        self.components_ = Vt[:k]
        self.explained_variance_ = explained_variance[:k]
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total if total > 0 else np.zeros(k)
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("Model has not been fitted yet")
        return X_transformed @ self.components_ + self.mean_
