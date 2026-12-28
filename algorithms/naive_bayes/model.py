"""Gaussian Naive Bayes from scratch."""
from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes classifier.

    Assumes features are independent and follow a normal distribution
    within each class.
    """

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing
        self.classes_: np.ndarray | None = None
        self.class_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None  # means
        self.var_: np.ndarray | None = None   # variances

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / len(y)

        n_classes = len(self.classes_)
        n_features = X.shape[1]
        self.theta_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.theta_[i] = X_c.mean(axis=0)
            self.var_[i] = X_c.var(axis=0) + self.var_smoothing
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        assert self.theta_ is not None and self.var_ is not None and self.class_prior_ is not None
        joint = []
        for i in range(len(self.classes_)):
            log_prior = np.log(self.class_prior_[i])
            # log Gaussian pdf (up to constant)
            log_prob = -0.5 * np.sum(np.log(2 * np.pi * self.var_[i]))
            log_prob -= 0.5 * np.sum(((X - self.theta_[i]) ** 2) / self.var_[i], axis=1)
            joint.append(log_prior + log_prob)
        return np.array(joint).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        jll = self._joint_log_likelihood(X)
        # softmax
        jll = jll - jll.max(axis=1, keepdims=True)
        exp = np.exp(jll)
        return exp / exp.sum(axis=1, keepdims=True)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
