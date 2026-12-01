"""Tests for F07 -- Continuous Optimization (MML Ch. 7)."""
import numpy as np
import pytest

from foundations_assignments import f07_optimization as f07
from _helpers import forbidden_usages, require_implemented


def _quad(A, b):
    f = lambda x: float(0.5 * x @ A @ x + b @ x)
    g = lambda x: A @ x + b
    h = lambda x: A
    return f, g, h


def test_no_forbidden_imports():
    require_implemented(f07)
    assert forbidden_usages(f07) == [], "forbidden imports/usages found"


def test_gradient_descent_quadratic():
    A = np.array([[2.0, 0.0], [0.0, 4.0]])
    b = np.array([-2.0, -4.0])
    f, g, _ = _quad(A, b)
    x, hist = f07.gradient_descent(f, g, np.array([0.0, 0.0]), lr=0.1, n_iter=200)
    assert hist.shape == (201, 2)
    assert np.allclose(hist[0], [0.0, 0.0])
    assert np.allclose(hist[-1], x)
    assert np.allclose(x, [1.0, 1.0], atol=1e-6)
    losses = [f(h) for h in hist]
    assert all(losses[i + 1] <= losses[i] + 1e-12 for i in range(len(losses) - 1))


def test_gradient_descent_history_shape():
    f = lambda x: float(np.sum(x ** 2))
    g = lambda x: 2 * x
    x, hist = f07.gradient_descent(f, g, np.array([1.0, 2.0, 3.0]), lr=0.1, n_iter=10)
    assert hist.shape == (11, 3)
    assert np.allclose(hist[0], [1.0, 2.0, 3.0])
    assert np.allclose(x, hist[-1])


def test_gradient_descent_momentum():
    A = np.array([[2.0, 0.0], [0.0, 4.0]])
    b = np.array([-2.0, -4.0])
    f, g, _ = _quad(A, b)
    x, hist = f07.gradient_descent_momentum(f, g, np.array([0.0, 0.0]), lr=0.05, momentum=0.9, n_iter=200)
    assert hist.shape == (201, 2)
    assert np.allclose(x, [1.0, 1.0], atol=1e-4)
    # momentum with momentum=0 matches plain GD
    x0, _ = f07.gradient_descent_momentum(f, g, np.array([0.0, 0.0]), lr=0.1, momentum=0.0, n_iter=50)
    x1, _ = f07.gradient_descent(f, g, np.array([0.0, 0.0]), lr=0.1, n_iter=50)
    assert np.allclose(x0, x1)


def test_adam():
    A = np.array([[2.0, 0.0], [0.0, 4.0]])
    b = np.array([-2.0, -4.0])
    f, g, _ = _quad(A, b)
    x, hist = f07.adam(f, g, np.array([0.0, 0.0]), lr=0.1, n_iter=500)
    assert hist.shape == (501, 2)
    assert np.allclose(x, [1.0, 1.0], atol=1e-3)
    # Adam on a 1-D quadratic from far away
    f1 = lambda x: float((x[0] - 3.0) ** 2)
    g1 = lambda x: np.array([2 * (x[0] - 3.0)])
    x1, _ = f07.adam(f1, g1, np.array([0.0]), lr=0.1, n_iter=300)
    assert x1[0] == pytest.approx(3.0, abs=1e-2)


def test_newton_method_quadratic():
    A = np.array([[2.0, 0.5], [0.5, 3.0]])
    b = np.array([1.0, -2.0])
    f, g, h = _quad(A, b)
    x, hist = f07.newton_method(f, g, h, np.array([5.0, -5.0]), n_iter=50)
    assert hist.shape == (51, 2)
    assert np.allclose(x, [-0.69565217, 0.7826087], atol=1e-6)
    # Newton converges in one step on a quadratic: history[1] is already optimal
    assert np.allclose(hist[1], x, atol=1e-8)


def test_backtracking_line_search():
    f = lambda x: float(np.sum(x ** 2))
    g = lambda x: 2 * x
    x = np.array([1.0, 1.0])
    d = -g(x)
    alpha = f07.backtracking_line_search(f, g, x, d)
    assert 0.0 < alpha <= 1.0
    # Armijo condition holds at the returned alpha
    assert f(x + alpha * d) <= f(x) + 1e-4 * alpha * float(g(x) @ d) + 1e-12
    # steep quadratic needs a small step
    f2 = lambda x: float(100 * x[0] ** 2 + x[1] ** 2)
    g2 = lambda x: np.array([200 * x[0], 2 * x[1]])
    a2 = f07.backtracking_line_search(f2, g2, np.array([1.0, 1.0]), -g2(np.array([1.0, 1.0])))
    assert a2 < 1.0
    assert f2(np.array([1.0, 1.0]) + a2 * -g2(np.array([1.0, 1.0]))) < f2(np.array([1.0, 1.0]))


def test_lagrange_equality_quadratic():
    # minimise 0.5 ||x||^2 subject to x1 + x2 = 1  ->  x = (0.5, 0.5)
    x, lam = f07.lagrange_equality_quadratic(np.eye(2), np.zeros(2),
                                             np.array([[1.0, 1.0]]), np.array([1.0]))
    assert np.allclose(x, [0.5, 0.5], atol=1e-10)
    assert np.allclose(np.array([[1.0, 1.0]]) @ x, [1.0])
    # minimise 0.5 x^T Q x + c^T x s.t. x1 = 2
    Q = np.array([[2.0, 0.0], [0.0, 2.0]])
    x2, _ = f07.lagrange_equality_quadratic(Q, np.array([0.0, -4.0]),
                                            np.array([[1.0, 0.0]]), np.array([2.0]))
    assert np.allclose(x2, [2.0, 2.0], atol=1e-10)


def test_projected_gradient_descent_box():
    f = lambda x: float(np.sum((x - 5.0) ** 2))
    g = lambda x: 2 * (x - 5.0)
    x, hist = f07.projected_gradient_descent_box(f, g, np.array([0.0, 0.0]), lo=0.0, hi=2.0,
                                                 lr=0.1, n_iter=200)
    assert hist.shape == (201, 2)
    assert np.allclose(x, [2.0, 2.0], atol=1e-6)
    assert np.all(hist >= 0.0) and np.all(hist <= 2.0)
    # unconstrained optimum inside the box is reached
    x2, _ = f07.projected_gradient_descent_box(f, g, np.array([0.0, 0.0]), lo=-10.0, hi=10.0,
                                               lr=0.1, n_iter=200)
    assert np.allclose(x2, [5.0, 5.0], atol=1e-6)


def test_is_positive_semidefinite():
    assert f07.is_positive_semidefinite(np.eye(3))
    assert f07.is_positive_semidefinite(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert f07.is_positive_semidefinite(np.zeros((2, 2)))
    assert f07.is_positive_semidefinite(np.array([[1.0, 2.0], [2.0, 1.0]])) is False
    assert not f07.is_positive_semidefinite(np.diag([1.0, -0.5]))
    with pytest.raises(ValueError):
        f07.is_positive_semidefinite(np.ones((2, 3)))


def test_gradient_descent_1d():
    f = lambda x: float((x[0] - 3.0) ** 2)
    g = lambda x: np.array([2 * (x[0] - 3.0)])
    x, hist = f07.gradient_descent(f, g, np.array([0.0]), lr=0.1, n_iter=100)
    assert x[0] == pytest.approx(3.0, abs=1e-6)
    assert hist.shape == (101, 1)


def test_newton_method_1d():
    f = lambda x: float((x[0] - 2.0) ** 2 + 1.0)
    g = lambda x: np.array([2 * (x[0] - 2.0)])
    h = lambda x: np.array([[2.0]])
    x, hist = f07.newton_method(f, g, h, np.array([10.0]), n_iter=10)
    assert x[0] == pytest.approx(2.0, abs=1e-10)
    assert hist[1, 0] == pytest.approx(2.0, abs=1e-10)


def test_projected_gd_start_outside_box():
    f = lambda x: float(np.sum(x ** 2))
    g = lambda x: 2 * x
    x, hist = f07.projected_gradient_descent_box(f, g, np.array([100.0, -100.0]),
                                                 lo=-1.0, hi=1.0, lr=0.1, n_iter=100)
    assert np.allclose(hist[0], [1.0, -1.0])
    assert np.allclose(x, [0.0, 0.0], atol=1e-6)


def test_is_psd_diagonal():
    assert f07.is_positive_semidefinite(np.diag([0.0, 1.0, 5.0]))
    assert not f07.is_positive_semidefinite(np.diag([1.0, -1e-6]))
