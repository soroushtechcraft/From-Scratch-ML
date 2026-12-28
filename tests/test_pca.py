import numpy as np

from algorithms.pca import PCA


def test_pca_reconstructs() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 5))
    pca = PCA(n_components=5).fit(X)
    X_rec = pca.inverse_transform(pca.transform(X))
    assert np.allclose(X, X_rec, atol=1e-8)


def test_explained_variance_sum() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    pca = PCA().fit(X)
    assert pca.explained_variance_ratio_ is not None
    assert abs(pca.explained_variance_ratio_.sum() - 1.0) < 1e-8


def test_dimensionality_reduction() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 6))
    pca = PCA(n_components=2).fit(X)
    transformed = pca.transform(X)
    assert transformed.shape == (50, 2)
