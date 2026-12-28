import numpy as np

from algorithms.naive_bayes import GaussianNaiveBayes


def test_gaussian_nb_separable() -> None:
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=[0, 0], scale=0.5, size=(50, 2))
    X1 = rng.normal(loc=[3, 3], scale=0.5, size=(50, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 50 + [1] * 50)

    model = GaussianNaiveBayes().fit(X, y)
    assert model.score(X, y) > 0.9


def test_predict_proba_sums_to_one() -> None:
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y = np.array([0, 0, 1])
    model = GaussianNaiveBayes().fit(X, y)
    proba = model.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)
