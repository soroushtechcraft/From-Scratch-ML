import numpy as np

from algorithms.kmeans import KMeans


def test_two_well_separated_clusters() -> None:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0, 0], scale=0.3, size=(50, 2))
    c2 = rng.normal(loc=[5, 5], scale=0.3, size=(50, 2))
    X = np.vstack([c1, c2])

    model = KMeans(n_clusters=2, random_state=0).fit(X)
    assert model.cluster_centers_ is not None
    assert len(np.unique(model.labels_)) == 2
    # centroids should be close to true centers
    centers = np.sort(model.cluster_centers_, axis=0)
    assert np.allclose(centers[0], [0, 0], atol=0.5)
    assert np.allclose(centers[1], [5, 5], atol=0.5)


def test_predict() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 10.1]])
    model = KMeans(n_clusters=2, random_state=0).fit(X)
    labels = model.predict(X)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
