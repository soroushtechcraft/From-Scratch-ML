"""K-Means clustering from scratch."""
from __future__ import annotations

import numpy as np


class KMeans:
    """
    K-Means clustering with k-means++ initialization.

    Parameters
    ----------
    n_clusters : int
    max_iter : int
    tol : float
        Relative tolerance on centroid movement.
    random_state : int | None
    """

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0

    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """k-means++ initialization."""
        n = X.shape[0]
        centroids = np.empty((self.n_clusters, X.shape[1]))
        # first centroid random
        idx = rng.integers(0, n)
        centroids[0] = X[idx]
        for c in range(1, self.n_clusters):
            # distance to nearest existing centroid
            dists = np.min(
                np.linalg.norm(X[:, None, :] - centroids[None, :c, :], axis=2) ** 2,
                axis=1,
            )
            probs = dists / dists.sum()
            idx = rng.choice(n, p=probs)
            centroids[c] = X[idx]
        return centroids

    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if self.n_clusters > len(X):
            raise ValueError("n_clusters cannot exceed number of samples")

        rng = np.random.default_rng(self.random_state)
        centroids = self._init_centroids(X, rng)

        for i in range(self.max_iter):
            # assignment step
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)

            # update step
            new_centroids = np.copy(centroids)
            for c in range(self.n_clusters):
                mask = labels == c
                if np.any(mask):
                    new_centroids[c] = X[mask].mean(axis=0)

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            self.n_iter_ = i + 1
            if shift < self.tol:
                break

        self.cluster_centers_ = centroids
        self.labels_ = labels
        self.inertia_ = float(np.sum((X - centroids[labels]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.cluster_centers_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        dists = np.linalg.norm(X[:, None, :] - self.cluster_centers_[None, :, :], axis=2)
        return np.argmin(dists, axis=1)
