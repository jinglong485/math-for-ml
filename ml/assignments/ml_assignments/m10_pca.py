"""
Assignment M10 -- Principal Component Analysis (MML Chapter 10).

Textbook: Mathematics for Machine Learning, Chapter 10.
Conventions: X is a data matrix (n, d) with one example per row. PCA
components are returned as rows of a (k, d) matrix, in descending order of
explained variance. Rules: NumPy only; np.linalg is allowed.
"""
import numpy as np
def centre_data(X):
    """MML Sec. 10.2 (principal component analysis): centre the data.

    X_centred = X - mean, where mean is the per-feature (column) mean.

    Args:
        X: Data matrix, shape (n, d).

    Returns:
        (X_centred, mean): the centred data, shape (n, d), and the
        per-feature mean, shape (d,).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def covariance_matrix(X):
    """MML Sec. 10.2 (principal component analysis): sample covariance.

    Sigma = (1 / (n - 1)) * X_c^T X_c, where X_c is the centred data
    (unbiased estimator, divided by n - 1).

    Args:
        X: Data matrix, shape (n, d).

    Returns:
        The covariance matrix, shape (d, d).

    Raises:
        ValueError: If X has fewer than 2 rows.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def pca_fit(X, n_components):
    """MML Sec. 10.3 (principal component analysis): eigendecomposition PCA.

    The principal components are the eigenvectors of the (unbiased) sample
    covariance matrix, ordered by descending eigenvalue. The explained
    variance of a component is its eigenvalue.

    Args:
        X: Data matrix, shape (n, d).
        n_components: Number of components, 1 <= n_components <= d.

    Returns:
        (components, explained_variance, mean): components of shape
        (n_components, d) whose rows are the unit eigenvectors, explained
        variance of shape (n_components,) in descending order, and the
        per-feature mean, shape (d,).

    Raises:
        ValueError: If n_components is out of range.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def pca_transform(X, components, mean):
    """MML Sec. 10.3 (principal component analysis): project onto components.

    Z = (X - mean) @ components^T, the coordinates of the data in the
    principal-component basis.

    Args:
        X: Data matrix, shape (n, d).
        components: Principal components, shape (k, d).
        mean: Per-feature mean, shape (d,).

    Returns:
        The projected data Z, shape (n, k).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def pca_reconstruct(Z, components, mean):
    """MML Sec. 10.4 (reconstruction): map latent coordinates back to data.

    X_hat = Z @ components + mean.

    Args:
        Z: Projected data, shape (n, k).
        components: Principal components, shape (k, d).
        mean: Per-feature mean, shape (d,).

    Returns:
        The reconstructed data, shape (n, d).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def explained_variance_ratio(explained_variance):
    """MML Sec. 10.3 (principal component analysis): variance ratios.

    ratio_i = explained_variance_i / sum_j explained_variance_j, so the
    returned ratios sum to 1 over all components passed in.

    Args:
        explained_variance: 1-D array of explained variances.

    Returns:
        The ratios, shape (n_components,), summing to 1.

    Raises:
        ValueError: If the total explained variance is not positive.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def reconstruction_error(X, X_hat):
    """MML Sec. 10.4 (reconstruction): mean squared reconstruction error.

    error = (1 / (n * d)) * sum_{i,j} (X_{ij} - X_hat_{ij})^2, the mean
    squared error per element.

    Args:
        X: Original data, shape (n, d).
        X_hat: Reconstructed data, same shape.

    Returns:
        The mean squared error per element as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def pca_dual_fit(X, n_components):
    """MML Sec. 10.6 (dual PCA): PCA via the Gram matrix, for n < d.

    With centred data X_c (n, d), the Gram matrix G = X_c X_c^T (n, n)
    shares its nonzero eigenvalues with (n - 1) * Sigma. If u is a unit
    eigenvector of G with eigenvalue lam > 0, then
    v = X_c^T u / sqrt(lam) is the corresponding unit eigenvector of the
    covariance matrix, with explained variance lam / (n - 1).

    Args:
        X: Data matrix, shape (n, d).
        n_components: Number of components, 1 <= n_components <= min(n, d).

    Returns:
        (components, explained_variance, mean), as in pca_fit.

    Raises:
        ValueError: If n_components is out of range.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def choose_n_components(explained_variance, threshold=0.95):
    """MML Sec. 10.5 (choosing components): smallest k reaching a threshold.

    With ratios = explained_variance / sum(explained_variance), return the
    smallest k such that sum_{i<k} ratio_i >= threshold.

    Args:
        explained_variance: 1-D array of explained variances (descending).
        threshold: Target cumulative ratio, in (0, 1].

    Returns:
        The smallest k (int) whose cumulative ratio reaches threshold;
        len(explained_variance) if the threshold is only reached by all
        components.

    Raises:
        ValueError: If threshold is not in (0, 1].
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

