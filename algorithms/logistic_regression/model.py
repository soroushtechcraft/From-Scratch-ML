"""Binary Logistic Regression from scratch (Gradient Descent)."""
from __future__ import annotations

import numpy as np


class LogisticRegression:
    """
    Binary logistic regression trained with batch gradient descent.

    Parameters
    ----------
    lr : float
        Learning rate.
    max_iter : int
    tol : float
        Stop when loss change is below this value.
    fit_intercept : bool
    """

    def __init__(
        self,
        lr: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_iter_: int = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        # numerically stable sigmoid
        return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if len(X) != len(y):
            raise ValueError("X and y length mismatch")
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("y must contain only 0 and 1")

        X_design = self._add_intercept(X)
        theta = np.zeros(X_design.shape[1])
        prev_loss = np.inf

        for i in range(self.max_iter):
            logits = X_design @ theta
            probs = self._sigmoid(logits)
            # binary cross-entropy
            eps = 1e-15
            loss = -np.mean(y * np.log(probs + eps) + (1 - y) * np.log(1 - probs + eps))
            grad = (X_design.T @ (probs - y)) / len(y)
            theta -= self.lr * grad
            self.n_iter_ = i + 1
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss

        if self.fit_intercept:
            self.intercept_ = float(theta[0])
            self.coef_ = theta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = theta
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        logits = X @ self.coef_ + self.intercept_
        return self._sigmoid(logits)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y = np.asarray(y).ravel()
        pred = self.predict(X)
        return float(np.mean(pred == y))
