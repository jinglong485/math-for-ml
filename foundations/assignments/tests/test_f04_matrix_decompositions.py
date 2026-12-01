"""Tests for F04 -- Matrix Decompositions (MML Ch. 4)."""
import numpy as np
import pytest

from foundations_assignments import f04_matrix_decompositions as f04
from _helpers import (forbidden_usages, require_implemented, random_matrix,
                      random_spd, ref_det, ref_eigh, ref_cholesky, ref_svd,
                      ref_cond, assert_orthonormal_columns, max_abs)


def test_no_forbidden_imports():
    require_implemented(f04)
    assert forbidden_usages(f04) == [], "forbidden imports/usages found"


def test_determinant():
    assert f04.determinant([[2.0, 1.0], [1.0, 3.0]]) == pytest.approx(5.0)
    assert f04.determinant(np.eye(3)) == pytest.approx(1.0)
    assert f04.determinant([[1.0, 2.0], [2.0, 4.0]]) == pytest.approx(0.0, abs=1e-12)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((4, 4))
    assert f04.determinant(A) == pytest.approx(ref_det(A), rel=1e-9, abs=1e-9)
    with pytest.raises(ValueError):
        f04.determinant(np.ones((2, 3)))


def test_matrix_trace():
    assert f04.matrix_trace([[1.0, 2.0], [3.0, 4.0]]) == pytest.approx(5.0)
    rng = np.random.default_rng(1)
    A = rng.standard_normal((5, 5))
    assert f04.matrix_trace(A) == pytest.approx(float(np.trace(A)))
    with pytest.raises(ValueError):
        f04.matrix_trace(np.ones((2, 3)))


def test_eigenvalues_symmetric():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    assert np.allclose(f04.eigenvalues_symmetric(A), [3.0, 1.0])
    rng = np.random.default_rng(2)
    B = rng.standard_normal((5, 5))
    S = B + B.T
    assert np.allclose(f04.eigenvalues_symmetric(S), ref_eigh(S)[0][::-1], atol=1e-10)
    assert np.all(np.diff(f04.eigenvalues_symmetric(S)) <= 1e-12)
    with pytest.raises(ValueError):
        f04.eigenvalues_symmetric(np.ones((2, 3)))


def test_eigendecomposition_symmetric():
    rng = np.random.default_rng(3)
    B = rng.standard_normal((4, 4))
    S = B + B.T
    w, V = f04.eigendecomposition_symmetric(S)
    assert w.shape == (4,) and V.shape == (4, 4)
    assert_orthonormal_columns(V, tol=1e-10)
    assert np.allclose(V @ np.diag(w) @ V.T, S, atol=1e-10)
    assert np.allclose(w, ref_eigh(S)[0][::-1], atol=1e-10)


def test_cholesky():
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    L = f04.cholesky(A)
    assert np.allclose(L @ L.T, A)
    assert np.allclose(L, ref_cholesky(A), atol=1e-12)
    assert np.allclose(L, np.tril(L))
    S = random_spd(4, seed=7)
    assert np.allclose(f04.cholesky(S) @ f04.cholesky(S).T, S, atol=1e-10)
    with pytest.raises(ValueError):
        f04.cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        f04.cholesky(np.array([[-1.0, 0.0], [0.0, 1.0]]))


def test_svd_tall():
    A = random_matrix(6, 4, seed=5)
    U, s, Vt = f04.svd_from_scratch(A)
    assert U.shape == (6, 6) and s.shape == (4,) and Vt.shape == (4, 4)
    assert np.allclose(s, ref_svd(A, compute_uv=False), atol=1e-10)
    assert_orthonormal_columns(U, tol=1e-10)
    assert_orthonormal_columns(Vt.T, tol=1e-10)
    assert np.allclose(U[:, :4] @ np.diag(s) @ Vt, A, atol=1e-10)


def test_svd_wide():
    A = random_matrix(3, 5, seed=6)
    U, s, Vt = f04.svd_from_scratch(A)
    assert U.shape == (3, 3) and s.shape == (3,) and Vt.shape == (5, 5)
    assert np.allclose(s, ref_svd(A, compute_uv=False), atol=1e-10)
    assert np.allclose(U @ np.diag(s) @ Vt[:3, :], A, atol=1e-10)
    # rank-deficient: tiny singular values are zeroed
    B = random_matrix(4, 4, rank=2, seed=8)
    _, s2, _ = f04.svd_from_scratch(B)
    assert s2[2] == pytest.approx(0.0, abs=1e-8) and s2[3] == pytest.approx(0.0, abs=1e-8)


def test_low_rank_approximation():
    A = random_matrix(5, 4, seed=9)
    Ak = f04.low_rank_approximation(A, 2)
    assert Ak.shape == A.shape
    U, s, Vt = ref_svd(A, full_matrices=False)
    assert np.allclose(Ak, (U[:, :2] * s[:2]) @ Vt[:2, :], atol=1e-10)
    assert np.allclose(f04.low_rank_approximation(A, 0), np.zeros_like(A))
    assert np.allclose(f04.low_rank_approximation(A, 4), A, atol=1e-10)
    with pytest.raises(ValueError):
        f04.low_rank_approximation(A, 5)


def test_solve_via_cholesky():
    S = random_spd(4, seed=10)
    rng = np.random.default_rng(10)
    b = rng.standard_normal(4)
    x = f04.solve_via_cholesky(S, b)
    assert np.allclose(S @ x, b, atol=1e-10)
    with pytest.raises(ValueError):
        f04.solve_via_cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]), [1.0, 1.0])


def test_matrix_condition_number():
    assert f04.matrix_condition_number(np.eye(3)) == pytest.approx(1.0)
    A = random_matrix(4, 4, kappa=100.0, seed=11)
    assert f04.matrix_condition_number(A) == pytest.approx(ref_cond(A), rel=1e-6)
    assert f04.matrix_condition_number(np.array([[1.0, 2.0], [2.0, 4.0]])) == float("inf")


def test_eigenvalues_diagonal():
    assert np.allclose(f04.eigenvalues_symmetric(np.diag([1.0, 5.0, -2.0])), [5.0, 1.0, -2.0])
    w, V = f04.eigendecomposition_symmetric(np.diag([3.0, 1.0]))
    assert np.allclose(w, [3.0, 1.0])
    assert np.allclose(np.abs(V), np.eye(2))


def test_determinant_triangular():
    assert f04.determinant([[2.0, 9.0, 9.0], [0.0, 3.0, 9.0], [0.0, 0.0, 4.0]]) == pytest.approx(24.0)
    assert f04.determinant([[5.0]]) == pytest.approx(5.0)


def test_svd_diagonal_matrix():
    U, s, Vt = f04.svd_from_scratch(np.diag([3.0, 1.0, 0.5]))
    assert np.allclose(s, [3.0, 1.0, 0.5], atol=1e-10)
    assert np.allclose(U @ np.diag(s) @ Vt, np.diag([3.0, 1.0, 0.5]), atol=1e-10)


def test_cholesky_identity():
    assert np.allclose(f04.cholesky(np.eye(3)), np.eye(3))
    assert np.allclose(f04.cholesky(np.array([[25.0]])), [[5.0]])
