"""Tests for M12 -- Support Vector Machines (MML Chapter 12). Run: pytest tests/test_m12_svm.py"""
import numpy as np
import pytest

from ml_assignments import m12_svm as m12
from _helpers import forbidden_usages, require_implemented, rand


def test_no_forbidden_imports():
    require_implemented(m12)
    assert forbidden_usages(m12) == []


def _separable(seed=0, n=50, sep=2.0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.standard_normal((n, 2)) + np.array([sep, 0.0]),
                   rng.standard_normal((n, 2)) + np.array([-sep, 0.0])])
    y = np.array([1] * n + [-1] * n)
    return X, y


def test_hinge_loss():
    assert m12.hinge_loss(np.array([1, -1]), np.array([1.0, -1.0])) == pytest.approx(0.0)
    assert m12.hinge_loss(np.array([1, -1]), np.array([0.0, 0.0])) == pytest.approx(1.0)
    # a wrong sign with margin 2 costs 3
    assert m12.hinge_loss(np.array([1]), np.array([-2.0])) == pytest.approx(3.0)
    # a correct prediction inside the margin still costs something
    assert m12.hinge_loss(np.array([1]), np.array([0.5])) == pytest.approx(0.5)
    y, s = np.array([1, -1, 1]), np.array([0.2, -0.5, 2.0])
    assert m12.hinge_loss(y, s) == pytest.approx(float(np.mean(np.maximum(0, 1 - y * s))))


def test_svm_primal_objective():
    X, y = _separable()
    w = np.array([1.0, 0.0])
    obj = m12.svm_primal_objective(w, 0.0, X, y, C=1.0)
    scores = X @ w
    assert obj == pytest.approx(0.5 + float(np.sum(np.maximum(0, 1 - y * scores))))
    # zero weights: objective is just C * n (every hinge is 1)
    assert m12.svm_primal_objective(np.zeros(2), 0.0, X, y, C=2.0) == pytest.approx(2.0 * 100)
    # larger C weights the hinge term more
    assert m12.svm_primal_objective(w, 0.0, X, y, C=10.0) > obj


def test_kernel_matrix_linear():
    X1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    X2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(m12.kernel_matrix(X1, X2, kernel="linear"), X1 @ X2.T)
    K = m12.kernel_matrix(X1, X1, kernel="linear")
    assert np.allclose(K, K.T)
    assert np.all(np.linalg.eigvalsh(K) >= -1e-10)  # PSD


def test_kernel_matrix_rbf():
    X1 = np.array([[0.0, 0.0], [1.0, 0.0]])
    K = m12.kernel_matrix(X1, X1, kernel="rbf", gamma=1.0)
    assert K[0, 0] == pytest.approx(1.0) and K[1, 1] == pytest.approx(1.0)
    assert K[0, 1] == pytest.approx(np.exp(-1.0))
    assert np.allclose(K, K.T)
    # default gamma is 1/d
    assert np.allclose(m12.kernel_matrix(X1, X1, kernel="rbf"),
                       m12.kernel_matrix(X1, X1, kernel="rbf", gamma=0.5))


def test_kernel_matrix_poly():
    X1 = np.array([[1.0, 2.0]])
    X2 = np.array([[3.0, 4.0]])
    # gamma defaults to 1/2: (0.5 * 11 + 1)^2 = 42.25
    assert m12.kernel_matrix(X1, X2, kernel="poly") == pytest.approx(42.25)
    assert m12.kernel_matrix(X1, X2, kernel="poly", gamma=1.0, degree=2, coef0=0.0) == pytest.approx(121.0)
    with pytest.raises(ValueError):
        m12.kernel_matrix(X1, X2, kernel="sigmoid")


def test_svm_sgd_separates_linearly_separable_data():
    X, y = _separable(seed=1)
    w, b = m12.svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0)
    assert w.shape == (2,) and isinstance(b, float)
    pred = m12.svm_predict(X, w, b)
    assert np.mean(pred == y) >= 0.95
    # deterministic
    w2, b2 = m12.svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0)
    assert np.allclose(w, w2) and b == b2


def test_svm_sgd_reduces_objective():
    X, y = _separable(seed=2)
    w0, b0 = np.zeros(2), 0.0
    obj0 = m12.svm_primal_objective(w0, b0, X, y, C=1.0)
    w, b = m12.svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0)
    assert m12.svm_primal_objective(w, b, X, y, C=1.0) < obj0
    # more epochs does not hurt much on separable data
    w_long, b_long = m12.svm_sgd(X, y, C=1.0, lr=0.01, epochs=200, seed=0)
    assert np.mean(m12.svm_predict(X, w_long, b_long) == y) >= 0.95


def test_svm_predict_and_decision_function():
    w = np.array([1.0, 0.0])
    X = np.array([[2.0, 5.0], [-2.0, 5.0], [0.0, 5.0]])
    assert np.allclose(m12.decision_function(X, w, 0.0), [2.0, -2.0, 0.0])
    assert np.array_equal(m12.svm_predict(X, w, 0.0), [1, -1, 1])  # score 0 -> +1
    assert np.array_equal(m12.svm_predict(X, w, -3.0), [-1, -1, -1])
    assert set(np.unique(m12.svm_predict(rand(10, 2, seed=0), w, 0.0))) <= {-1, 1}


def test_geometric_margin():
    assert m12.geometric_margin(np.array([3.0, 4.0])) == pytest.approx(2.0 / 5.0)
    assert m12.geometric_margin(np.array([1.0, 0.0])) == pytest.approx(2.0)
    assert m12.geometric_margin(np.array([0.0, 0.0, 2.0])) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m12.geometric_margin(np.zeros(3))


def test_dual_objective():
    y = np.array([1.0, -1.0])
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    alphas = np.array([0.5, 0.5])
    # sum alpha - 0.5 * (0.25 + 0.25) = 1 - 0.25
    assert m12.dual_objective(alphas, y, K) == pytest.approx(0.75)
    assert m12.dual_objective(np.zeros(2), y, K) == pytest.approx(0.0)
    # manual computation on a random kernel
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    K3 = A @ A.T
    y3 = np.array([1.0, 1.0, -1.0, -1.0])
    a3 = np.array([0.2, 0.3, 0.1, 0.4])
    ay = a3 * y3
    assert m12.dual_objective(a3, y3, K3) == pytest.approx(float(np.sum(a3) - 0.5 * ay @ K3 @ ay))


def test_support_vectors():
    alphas = np.array([0.0, 1e-7, 0.5, 2.0, 1e-6])
    assert np.array_equal(m12.support_vectors(alphas), [2, 3])
    assert np.array_equal(m12.support_vectors(alphas, tol=1e-8), [1, 2, 3, 4])
    assert len(m12.support_vectors(np.zeros(5))) == 0


def test_svm_learns_one_dimensional_problem():
    rng = np.random.default_rng(4)
    X = np.concatenate([rng.standard_normal((40, 1)) + 2.0, rng.standard_normal((40, 1)) - 2.0])
    y = np.array([1] * 40 + [-1] * 40)
    w, b = m12.svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0)
    assert np.mean(m12.svm_predict(X, w, b) == y) >= 0.95
    assert w[0] > 0  # positive slope separates +2 from -2
