"""
Assignment F02 -- Linear Algebra (MML Chapter 2).

Rules: no numpy.linalg (or scipy). In this file, ``dot`` and ``matmul``
must use loops only (no ``@``, ``np.dot``, ``np.matmul``, ``np.inner``,
``np.einsum``). Other functions may use ``@``.
"""
import numpy as np


def _as_float_array(a):
    return np.array(a, dtype=float)


def dot(u, v):
    """Return the dot product u . v = sum_i u_i v_i as a Python float.

    MML Sec. 2.3 (inner product / dot product).

    Args:
        u, v: 1-D array-likes of the same length.
    Returns:
        float: the dot product.
    Raises:
        ValueError: if the lengths differ.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def matmul(A, B):
    """Return the matrix product A B using loops.

    MML Sec. 2.2 (matrix multiplication): (AB)_{ij} = sum_k A_{ik} B_{kj}.

    Args:
        A: (m x n) array-like. B: (n x p) array-like.
    Returns:
        (m x p) float array.
    Raises:
        ValueError: if the inner dimensions do not match.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def solve_linear_system(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting.

    MML Sec. 2.2 (solving systems of linear equations).

    Args:
        A: (n x n) array-like. b: (n,) array-like.
    Returns:
        (n,) float array x with A x = b.
    Raises:
        ValueError: if A is not square, shapes mismatch, or A is singular.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def matrix_inverse(A):
    """Return A^{-1} by Gauss-Jordan elimination on [A | I].

    MML Sec. 2.2 (inverse matrix): A A^{-1} = A^{-1} A = I.

    Args:
        A: (n x n) array-like.
    Returns:
        (n x n) float array, the inverse of A.
    Raises:
        ValueError: if A is not square or is singular.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def matrix_rank(A, tol=1e-10):
    """Return the rank of A via row-echelon form / Gaussian elimination.

    MML Sec. 2.2/2.5 (rank: number of linearly independent rows/columns).

    Args:
        A: (m x n) array-like. tol: relative tolerance for a zero pivot.
    Returns:
        int: the rank of A.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def column_space_basis(A):
    """Return a basis for the column space of A (independent columns of A).

    MML Sec. 2.4 (vector spaces / column space): the span of the columns.

    Args:
        A: (m x n) array-like.
    Returns:
        (m x k) float array whose columns are independent columns of A,
        k = rank(A).
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def null_space_basis(A, tol=1e-10):
    """Return a basis for the null space {x : A x = 0}.

    MML Sec. 2.4 (null space / kernel), via RREF and free variables.

    Args:
        A: (m x n) array-like. tol: relative tolerance for a zero pivot.
    Returns:
        (n x k) float array whose columns span the null space; (n, 0) if
        the null space is trivial.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def is_in_span(v, vectors):
    """Return True if v lies in the span of the given vectors.

    MML Sec. 2.4 (span / linear combinations).

    Args:
        v: (n,) array-like. vectors: list of (n,) array-likes, or an
            (n x k) array whose columns are the vectors.
    Returns:
        bool: True iff v is a linear combination of the vectors.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def coordinates_in_basis(v, basis):
    """Return the coordinates of v in the given basis.

    MML Sec. 2.6 (basis / coordinates): v = B c, solve for c.

    Args:
        v: (n,) array-like. basis: (n x n) array whose columns form a basis.
    Returns:
        (n,) float array of coordinates c.
    Raises:
        ValueError: if the basis is not square or is singular.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def is_affine_independent(points):
    """Return True if the points are affinely independent.

    MML Sec. 2.4/2.6 (affine independence): points p_0..p_m are affinely
    independent iff p_1 - p_0, ..., p_m - p_0 are linearly independent.

    Args:
        points: (m x n) array-like, one point per row.
    Returns:
        bool: True iff the points are affinely independent.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError
