"""
Assignment F04 -- Matrix Decompositions (MML Chapter 4).

Rules: no numpy.linalg (or scipy). Eigenvalues by Jacobi iteration,
Cholesky and the SVD from scratch.
"""
import numpy as np


def determinant(A):
    """Return det(A) by Gaussian elimination (LU with partial pivoting).

    MML Sec. 4.1/4.2: det(A) = (-1)^(#swaps) * product of pivots.

    Args:
        A: (n x n) array-like.
    Returns:
        float: the determinant.
    Raises:
        ValueError: if A is not square.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def matrix_trace(A):
    """Return tr(A) = sum_i A_{ii}.

    MML Sec. 4.2 (trace).

    Args:
        A: (n x n) array-like.
    Returns:
        float: the trace.
    Raises:
        ValueError: if A is not square.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def eigenvalues_symmetric(A):
    """Return the eigenvalues of a symmetric matrix, sorted descending.

    MML Sec. 4.2/4.3 (eigendecomposition), by Jacobi iteration.

    Args:
        A: (n x n) symmetric array-like.
    Returns:
        (n,) float array of eigenvalues, sorted descending.
    Raises:
        ValueError: if A is not square.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def eigendecomposition_symmetric(A):
    """Return (w, V) for a symmetric matrix A = V diag(w) V^T.

    MML Sec. 4.2/4.3 (eigendecomposition), by Jacobi iteration.

    Args:
        A: (n x n) symmetric array-like.
    Returns:
        (w, V): w is a (n,) float array of eigenvalues sorted descending;
        V is a (n x n) float array whose columns are orthonormal
        eigenvectors, V[:, i] belonging to w[i].
    Raises:
        ValueError: if A is not square.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def cholesky(A):
    """Return the lower-triangular Cholesky factor L with A = L L^T.

    MML Sec. 4.3 (Cholesky decomposition).

    Args:
        A: (n x n) symmetric positive-definite array-like.
    Returns:
        (n x n) float array L, lower triangular.
    Raises:
        ValueError: if A is not square or not symmetric positive-definite.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def svd_from_scratch(A):
    """Return (U, s, Vt) with A = U diag(s) Vt, s sorted descending.

    MML Sec. 4.5 (singular value decomposition), via the eigendecomposition
    of A^T A (or A A^T when A is wide). Tiny singular values are zeroed.

    Args:
        A: (m x n) array-like.
    Returns:
        (U, s, Vt): U is (m x m) with orthonormal columns, s is a
        (min(m, n),) float array of singular values sorted descending,
        Vt is (n x n) with orthonormal rows.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def low_rank_approximation(A, k):
    """Return the best rank-k approximation of A (Eckart-Young).

    MML Sec. 4.5/10.5: A_k = U_k diag(s_k) Vt_k from the truncated SVD.

    Args:
        A: (m x n) array-like. k: target rank, 0 <= k <= min(m, n).
    Returns:
        (m x n) float array of rank at most k.
    Raises:
        ValueError: if k is out of range.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def solve_via_cholesky(A, b):
    """Solve A x = b for symmetric positive-definite A via Cholesky.

    MML Sec. 4.3: solve L y = b then L^T x = y by substitution.

    Args:
        A: (n x n) symmetric positive-definite array-like. b: (n,) array-like.
    Returns:
        (n,) float array x with A x = b.
    Raises:
        ValueError: if A is not square, shapes mismatch, or A is not SPD.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def matrix_condition_number(A):
    """Return cond_2(A) = s_max / s_min from the SVD.

    MML Sec. 4.5/2.7: the condition number; inf if A is singular.

    Args:
        A: (m x n) array-like.
    Returns:
        float: the 2-norm condition number (inf if singular).
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError
