import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.config import FEATURES, FINANCE, SEMESTER2
from src.data import load_split, load_train
from src.knn_scratch import KNNScratch
from src.models import make_preprocessor


def test_knn_by_hand():
    # Distances from 0 to the points 1, 2, 10 are 1, 2, 10. The 3 labels are 1, 0, 0.
    knn = KNNScratch(k=3).fit([[1], [2], [10]], [1, 0, 0])
    assert knn.kneighbors([[0]]).tolist() == [[0, 1, 2]]
    assert np.isclose(knn.predict_proba([[0]])[0, 1], 1 / 3)
    assert KNNScratch(k=1).fit([[1], [2], [10]], [1, 0, 0]).predict([[0]])[0] == 1


def test_knn_matches_sklearn_on_project_data():
    X, y = load_train()
    a, b, ya = X.iloc[:2500], X.iloc[2500:], y.iloc[:2500]
    prep = make_preprocessor().fit(a)
    A, B = prep.transform(a), prep.transform(b)
    for k in (1, 5, 31):
        ours = KNNScratch(k).fit(A, ya)
        ref = KNeighborsClassifier(k, algorithm="brute").fit(A, ya)
        d_ours = np.sort(ours.distances(B), axis=1)[:, :k]
        np.testing.assert_allclose(d_ours, ref.kneighbors(B)[0], atol=1e-6)
        np.testing.assert_allclose(ours.predict_proba(B), ref.predict_proba(B))
        np.testing.assert_array_equal(ours.predict(B), ref.predict(B))


def test_split_is_fixed_disjoint_and_stratified():
    a, b, ya, yb = load_split()
    a2, b2, _, _ = load_split()
    assert list(b.index) == list(b2.index)
    assert not set(a.index) & set(b.index)
    assert abs(ya.mean() - yb.mean()) < 0.005


def test_no_leaky_features():
    assert not set(FEATURES) & set(SEMESTER2 + FINANCE)
