"""Lab scratch: reference implementations from scratch (no numpy.linalg).

Mirrors the Foundations assignments, organised by MML chapter (Ch. 2-7).
Each function has a short docstring; run the demos in demos/ to see them
in action. Only NumPy (element-wise / @) is used.
"""
import numpy as np

# ---------------------------------------------------------------- Ch. 2: Linear Algebra

def _solve(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).ravel()
    n = A.shape[0]
    M = np.hstack([A.copy(), b.reshape(-1, 1)])
    eps = 1e-12 * max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    for c in range(n):
        piv = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[piv, c]) <= eps:
            raise ValueError("singular matrix")
        if piv != c:
            M[[c, piv]] = M[[piv, c]]
        for i in range(c + 1, n):
            f = M[i, c] / M[c, c]
            if f != 0.0:
                M[i, c:] = M[i, c:] - f * M[c, c:]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - float(np.sum(M[i, i + 1:n] * x[i + 1:]))) / M[i, i]
    return x


def solve_linear_system(A, b):
    """Solve A x = b (Ch. 2.2) by Gaussian elimination, partial pivoting."""
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    return _solve(A, b)


def matrix_inverse(A):
    """Return A^{-1} (Ch. 2.2) by solving A X = I column by column."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    return np.column_stack([_solve(A, np.eye(n)[:, j]) for j in range(n)])


def _rref(A, tol=1e-10):
    R = np.array(A, dtype=float).copy()
    m, n = R.shape
    eps = tol * max(1.0, float(np.max(np.abs(R))) if R.size else 0.0)
    pivots, r = [], 0
    for c in range(n):
        if r >= m:
            break
        piv = r + int(np.argmax(np.abs(R[r:, c])))
        if abs(R[piv, c]) <= eps:
            continue
        if piv != r:
            R[[r, piv]] = R[[piv, r]]
        R[r] = R[r] / R[r, c]
        for i in range(m):
            if i != r and R[i, c] != 0.0:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def matrix_rank(A, tol=1e-10):
    """Rank of A (Ch. 2.5): number of pivots in row-echelon form."""
    A = np.array(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return len(_rref(A, tol)[1])


# ---------------------------------------------------------------- Ch. 3: Analytic Geometry

def vector_norm(x, p=2):
    """p-norm (Ch. 3.1); the 2-norm is scaled so it cannot overflow."""
    x = np.array(x, dtype=float).ravel()
    if p == 1:
        return float(np.sum(np.abs(x)))
    if p == 2:
        m = float(np.max(np.abs(x))) if x.size else 0.0
        return 0.0 if m == 0.0 else float(m * np.sqrt(np.sum((x / m) ** 2)))
    if p == np.inf:
        return float(np.max(np.abs(x))) if x.size else 0.0
    raise ValueError("p must be 1, 2, or inf")


def angle_between(u, v):
    """Angle in [0, pi] (Ch. 3.2); cosine clipped to [-1, 1]."""
    u, v = np.array(u, dtype=float).ravel(), np.array(v, dtype=float).ravel()
    nu, nv = vector_norm(u), vector_norm(v)
    if nu == 0.0 or nv == 0.0:
        raise ValueError("zero vector has no angle")
    return float(np.arccos(np.clip(float(np.sum(u * v)) / (nu * nv), -1.0, 1.0)))


def gram_schmidt(vectors):
    """Orthonormalise columns by modified Gram-Schmidt (Ch. 3.3/3.4)."""
    V = np.array(vectors, dtype=float)
    if V.ndim == 1:
        V = V.reshape(-1, 1)
    n, k = V.shape
    Q = np.zeros((n, k))
    for j in range(k):
        w = V[:, j].copy()
        for i in range(j):
            w = w - float(np.sum(w * Q[:, i])) * Q[:, i]
        for i in range(j):
            w = w - float(np.sum(w * Q[:, i])) * Q[:, i]
        nrm = vector_norm(w)
        if nrm <= 1e-10:
            raise ValueError("vectors are linearly dependent")
        Q[:, j] = w / nrm
    return Q


def project_onto_subspace(v, basis):
    """Orthogonal projection onto span(basis) (Ch. 3.5): Q Q^T v."""
    v = np.array(v, dtype=float).ravel()
    Q = gram_schmidt(basis)
    return Q @ (Q.T @ v)


def rotation_matrix_2d(theta):
    """2-D rotation [[cos, -sin], [sin, cos]] (Ch. 3.7)."""
    c, s = float(np.cos(theta)), float(np.sin(theta))
    return np.array([[c, -s], [s, c]])


def rotation_matrix_3d(axis, theta):
    """3-D rotation by Rodrigues' formula (Ch. 3.7)."""
    axis = np.array(axis, dtype=float).ravel()
    nrm = vector_norm(axis)
    if nrm == 0.0:
        raise ValueError("axis must not be zero")
    k = axis / nrm
    c, s = float(np.cos(theta)), float(np.sin(theta))
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return c * np.eye(3) + s * K + (1.0 - c) * np.outer(k, k)


# ---------------------------------------------------------------- Ch. 4: Matrix Decompositions

def _jacobi_eigh(A, tol=1e-12, max_sweeps=100):
    """Jacobi eigendecomposition of a symmetric matrix -> (w, V), unsorted."""
    D = np.array(A, dtype=float).copy()
    n = D.shape[0]
    V = np.eye(n)
    for _ in range(max_sweeps):
        if float(np.sqrt(max(0.0, np.sum(D * D) - np.sum(np.diag(D) ** 2)))) <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(D[p, q]) <= 1e-15:
                    continue
                tau = (D[q, q] - D[p, p]) / (2.0 * D[p, q])
                t = np.sign(tau) / (abs(tau) + np.sqrt(1.0 + tau * tau)) if tau != 0.0 else 1.0
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    a, b_ = D[k, p], D[k, q]
                    D[k, p], D[k, q] = c * a - s * b_, s * a + c * b_
                for k in range(n):
                    a, b_ = D[p, k], D[q, k]
                    D[p, k], D[q, k] = c * a - s * b_, s * a + c * b_
                for k in range(n):
                    a, b_ = V[k, p], V[k, q]
                    V[k, p], V[k, q] = c * a - s * b_, s * a + c * b_
    return np.diag(D).copy(), V


def eigendecomposition_symmetric(A):
    """A = V diag(w) V^T for symmetric A (Ch. 4.2/4.3); w descending."""
    A = np.array(A, dtype=float)
    w, V = _jacobi_eigh(A)
    order = np.argsort(-w)
    return w[order], V[:, order]


def eigenvalues_symmetric(A):
    """Eigenvalues of a symmetric matrix (Ch. 4.2), sorted descending."""
    return eigendecomposition_symmetric(A)[0]


def determinant(A):
    """det(A) (Ch. 4.1) by elimination: sign * product of pivots."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    M, det = A.copy(), 1.0
    for c in range(n):
        piv = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[piv, c]) == 0.0:
            return 0.0
        if piv != c:
            M[[c, piv]] = M[[piv, c]]
            det = -det
        det *= M[c, c]
        for i in range(c + 1, n):
            f = M[i, c] / M[c, c]
            if f != 0.0:
                M[i, c:] = M[i, c:] - f * M[c, c:]
    return float(det)


def cholesky(A):
    """Lower Cholesky factor L with A = L L^T (Ch. 4.3)."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - float(np.sum(L[i, :j] * L[j, :j]))
            if i == j:
                if s <= 0.0:
                    raise ValueError("A is not positive-definite")
                L[i, j] = np.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def _complete_orthonormal(cols, n, tol=1e-10):
    basis = [c.copy() for c in cols]
    for j in range(n):
        if len(basis) >= n:
            break
        w = np.zeros(n); w[j] = 1.0
        for q in basis:
            w = w - float(np.sum(w * q)) * q
        nrm = float(np.sqrt(np.sum(w * w)))
        if nrm > tol:
            basis.append(w / nrm)
    return np.column_stack(basis)


def svd_from_scratch(A):
    """SVD A = U diag(s) Vt (Ch. 4.5) via eigendecomposition of A^T A / A A^T."""
    A = np.array(A, dtype=float)
    m, n = A.shape
    if m >= n:
        w, V = eigendecomposition_symmetric(A.T @ A)
        s = np.sqrt(np.maximum(w, 0.0))
        s = np.where(s <= 1e-12 * max(1.0, float(s[0]) if s.size else 0.0), 0.0, s)
        U = _complete_orthonormal([(A @ V[:, i]) / s[i] for i in range(n) if s[i] > 0.0], m)
        return U, s, V.T.copy()
    w, U = eigendecomposition_symmetric(A @ A.T)
    s = np.sqrt(np.maximum(w, 0.0))
    s = np.where(s <= 1e-12 * max(1.0, float(s[0]) if s.size else 0.0), 0.0, s)
    rows = [(U[:, i] @ A) / s[i] for i in range(m) if s[i] > 0.0]
    Vt = _complete_orthonormal(rows, n).T
    return U, s, Vt


def low_rank_approximation(A, k):
    """Best rank-k approximation (Ch. 4.5, Eckart-Young) from the SVD."""
    A = np.array(A, dtype=float)
    U, s, Vt = svd_from_scratch(A)
    if k == 0:
        return np.zeros_like(A)
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def matrix_condition_number(A):
    """cond_2(A) = s_max / s_min (Ch. 4.5); inf if singular."""
    _, s, _ = svd_from_scratch(A)
    if s.size == 0 or s[-1] <= 1e-12 * max(1.0, float(s[0])):
        return float("inf")
    return float(s[0] / s[-1])


# ---------------------------------------------------------------- Ch. 5: Vector Calculus

def numerical_gradient(f, x, h=1e-6):
    """Gradient by central differences (Ch. 5.1/5.2)."""
    x = np.array(x, dtype=float).ravel()
    grad = np.zeros_like(x)
    for i in range(x.shape[0]):
        xp, xm = x.copy(), x.copy()
        xp[i] += h; xm[i] -= h
        grad[i] = (float(f(xp)) - float(f(xm))) / (2.0 * h)
    return grad


def gradient_quadratic(A, b, x):
    """Gradient of 0.5 x^T A x + b^T x (Ch. 5.2): A x + b."""
    return np.array(A, dtype=float) @ np.array(x, dtype=float) + np.array(b, dtype=float)


def gradient_logistic_loss(X, y, w):
    """Gradient of mean logistic loss (Ch. 5.5): X^T (p - y) / n."""
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float).ravel()
    w = np.array(w, dtype=float).ravel()
    z = X @ w
    p = np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.where(z >= 0, z, 0.0))),
                 np.exp(z) / (1.0 + np.exp(z)))
    return (X.T @ (p - y)) / X.shape[0]


def backprop_affine(dy, W, x, b):
    """Backprop through y = W x + b (Ch. 5.5): (dy x^T, W^T dy, dy)."""
    dy = np.array(dy, dtype=float).ravel()
    W = np.array(W, dtype=float)
    x = np.array(x, dtype=float).ravel()
    return np.outer(dy, x), W.T @ dy, dy.copy()


# ---------------------------------------------------------------- Ch. 6: Probability

def gaussian_pdf(x, mu=0.0, sigma=1.0):
    """Univariate Gaussian density (Ch. 6.5)."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float(np.exp(-0.5 * ((float(x) - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)))


def log_sum_exp(a):
    """Stable log(sum exp(a)) (Ch. 6.5/6.6)."""
    a = np.array(a, dtype=float).ravel()
    m = float(np.max(a))
    return float(m + np.log(np.sum(np.exp(a - m))))


def beta_posterior(alpha, beta, successes, trials):
    """Beta posterior after binomial data (Ch. 6.7/8.1, conjugacy)."""
    if alpha <= 0 or beta <= 0 or successes < 0 or successes > trials:
        raise ValueError("invalid Beta posterior parameters")
    return float(alpha + successes), float(beta + trials - successes)


def empirical_mean_cov(X):
    """Empirical mean and unbiased (n-1) sample covariance (Ch. 6.4)."""
    X = np.array(X, dtype=float)
    mean = np.mean(X, axis=0)
    C = X - mean
    return mean, (C.T @ C) / (X.shape[0] - 1)


# ---------------------------------------------------------------- Ch. 7: Continuous Optimization

def gradient_descent(f, grad, x0, lr=0.1, n_iter=100):
    """Gradient descent (Ch. 7.1/7.2); returns (x, history of iterates)."""
    x = np.array(x0, dtype=float).ravel().copy()
    history = np.zeros((n_iter + 1, x.shape[0]))
    history[0] = x
    for i in range(n_iter):
        x = x - lr * np.array(grad(x), dtype=float).ravel()
        history[i + 1] = x
    return x, history


def lagrange_equality_quadratic(Q, c, A, b):
    """Minimise 0.5 x^T Q x + c^T x s.t. A x = b via the KKT system (Ch. 7.4)."""
    Q = np.array(Q, dtype=float)
    c = np.array(c, dtype=float).ravel()
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).ravel()
    n, m = Q.shape[0], A.shape[0]
    KKT = np.zeros((n + m, n + m))
    KKT[:n, :n] = Q; KKT[:n, n:] = A.T; KKT[n:, :n] = A
    sol = _solve(KKT, np.concatenate([-c, b]))
    return sol[:n], sol[n:]


def is_positive_semidefinite(A, tol=1e-10):
    """PSD check (Ch. 7.3/4.3) via Jacobi eigenvalues."""
    return bool(np.all(eigenvalues_symmetric(A) >= -tol))
