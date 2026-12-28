import numpy as np

from algorithms.logistic_regression import LogisticRegression


def test_separable_data() -> None:
    rng = np.random.default_rng(0)
    X_pos = rng.normal(loc=[2, 2], scale=0.4, size=(40, 2))
    X_neg = rng.normal(loc=[-2, -2], scale=0.4, size=(40, 2))
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * 40 + [0] * 40)

    model = LogisticRegression(lr=0.5, max_iter=2000).fit(X, y)
    acc = model.score(X, y)
    assert acc > 0.95


def test_predict_proba_range() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 0, 1])
    model = LogisticRegression(max_iter=500).fit(X, y)
    proba = model.predict_proba(X)
    assert np.all(proba >= 0) and np.all(proba <= 1)
