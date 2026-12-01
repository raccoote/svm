import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel, sigmoid_kernel
from sklearn.svm import SVC

from svm_assignment.scratch_svm import (
    KernelDualSVM,
    KernelPrimalSVM,
    LinearPrimalSVM,
    OneVsRest,
    kernel_matrix,
)


@pytest.fixture
def moons():
    X, y = make_moons(600, noise=0.2, random_state=0)
    y = np.where(y == 1, 1, -1)
    return X[:400], y[:400], X[400:], y[400:]


def test_kernel_matrix_matches_sklearn():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(5, 4)), rng.normal(size=(3, 4))
    np.testing.assert_allclose(kernel_matrix(A, B, "rbf", gamma=0.3), rbf_kernel(A, B, gamma=0.3))
    np.testing.assert_allclose(kernel_matrix(A, B, "poly", 0.5, 3, 1.0),
                               polynomial_kernel(A, B, 3, 0.5, 1.0))
    np.testing.assert_allclose(kernel_matrix(A, B, "sigmoid", 0.2, coef0=1.0),
                               sigmoid_kernel(A, B, 0.2, 1.0))


def test_dual_rbf_matches_sklearn_svc(moons):
    X_tr, y_tr, X_te, y_te = moons
    ours = KernelDualSVM(kernel="rbf", C=1.0, epochs=50).fit(X_tr, y_tr)
    ref = SVC(kernel="rbf", C=1.0).fit(X_tr, y_tr)
    assert abs(ours.accuracy(X_te, y_te) - ref.score(X_te, y_te)) <= 0.02
    assert 0 < ours.n_support_ < len(X_tr)
    objective = ours.history["objective"]
    assert objective[-1] >= objective[0]  # the dual objective is maximised


def test_primal_models_learn_and_record_history(moons):
    X_tr, y_tr, X_te, y_te = moons
    linear = LinearPrimalSVM(epochs=20).fit(X_tr, y_tr, X_te, y_te)
    kernel = KernelPrimalSVM(kernel="rbf", epochs=20).fit(X_tr, y_tr, X_te, y_te)
    assert linear.accuracy(X_te, y_te) > 0.8
    assert kernel.accuracy(X_te, y_te) > 0.9  # moons are not linearly separable
    for model in (linear, kernel):
        assert len(model.history["val_acc"]) == 20
    assert linear.history["hinge"][-1] < 1.0  # w = 0, b = 0 would give a hinge loss of 1
    assert kernel.history["hinge"][-1] < kernel.history["hinge"][0]


def test_one_vs_rest_multiclass():
    X, y = make_blobs(300, centers=4, cluster_std=1.0, random_state=0)
    model = OneVsRest(lambda: KernelDualSVM(kernel="rbf", epochs=10)).fit(X, y)
    assert len(model.models_) == 4
    assert np.mean(model.predict(X) == y) > 0.9
    assert len(model.mean_history("hinge")) == 10
