import numpy as np
import pytest

from algorithms.linear_regression import LinearRegression


def test_perfect_fit_normal() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 2))
    true_coef = np.array([1.5, -2.0])
    y = X @ true_coef + 3.0

    model = LinearRegression(solver="normal").fit(X, y)
    assert np.allclose(model.coef_, true_coef, atol=1e-5)
    assert abs(model.intercept_ - 3.0) < 1e-5
    assert model.score(X, y) > 0.999


def test_gradient_descent_converges() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 1))
    y = 2.0 * X.ravel() + 1.0 + rng.normal(scale=0.01, size=200)

    model = LinearRegression(solver="gd", lr=0.1, max_iter=2000).fit(X, y)
    assert abs(model.coef_[0] - 2.0) < 0.05
    assert abs(model.intercept_ - 1.0) < 0.05


def test_predict_shape() -> None:
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([2.0, 4.0, 6.0])
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    assert pred.shape == (3,)
