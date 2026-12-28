"""Linear Regression from scratch (Normal Equation + Gradient Descent)."""
from __future__ import annotations

import numpy as np
from typing import Literal


class LinearRegression:
    """
    Ordinary least squares linear regression.

    Supports two solvers:
    - "normal": closed-form solution via normal equations
    - "gd": batch gradient descent
    """

    def __init__(
        self,
        solver: Literal["normal", "gd"] = "normal",
        lr: float = 0.01,
        max_iter: int = 1000,
        tol: float = 1e-6,
        fit_intercept: bool = True,
    ) -> None:
        if solver not in ("normal", "gd"):
            raise ValueError("solver must be 'normal' or 'gd'")
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.solver = solver
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.n_iter_: int = 0

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        if not self.fit_intercept:
            return X
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")

        X_design = self._add_intercept(X)

        if self.solver == "normal":
            # θ = (XᵀX)⁻¹ Xᵀy
            xtx = X_design.T @ X_design
            # small ridge for numerical stability
            xtx += np.eye(xtx.shape[0]) * 1e-8
            theta = np.linalg.solve(xtx, X_design.T @ y)
            self.n_iter_ = 1
        else:
            theta = np.zeros(X_design.shape[1])
            prev_loss = np.inf
            for i in range(self.max_iter):
                pred = X_design @ theta
                error = pred - y
                grad = (X_design.T @ error) / len(y)
                theta -= self.lr * grad
                loss = np.mean(error ** 2)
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

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted yet")
        X = np.asarray(X, dtype=float)
        return X @ self.coef_ + self.intercept_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R²."""
        y = np.asarray(y, dtype=float).ravel()
        pred = self.predict(X)
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return float(1.0 - ss_res / ss_tot)
