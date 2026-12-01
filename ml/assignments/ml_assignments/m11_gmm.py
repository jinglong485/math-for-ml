"""
Assignment M11 -- Gaussian Mixture Models (MML Chapter 11).

Textbook: Mathematics for Machine Learning, Chapter 11.
Conventions: X is a data matrix (n, d) with one example per row; a mixture
has K components with weights (K,), means (K, d) and covariances (K, d, d).
Rules: NumPy only; np.linalg is allowed.
"""
import numpy as np
def e_step(X, weights, means, covs):
    """MML Sec. 11.2 (EM algorithm): the E-step, responsibilities.

    r_{ik} = w_k N(x_i | mu_k, Sigma_k) / sum_j w_j N(x_i | mu_j, Sigma_j),
    computed with a stable log-sum-exp so that no density underflows.

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,), summing to 1.
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        Responsibilities, shape (n, K), each row summing to 1.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def m_step(X, resp):
    """MML Sec. 11.2 (EM algorithm): the M-step, parameter updates.

    N_k = sum_i r_{ik}; w_k = N_k / n;
    mu_k = (1 / N_k) * sum_i r_{ik} x_i;
    Sigma_k = (1 / N_k) * sum_i r_{ik} (x_i - mu_k)(x_i - mu_k)^T
              + 1e-6 * I (regularisation keeps covariances invertible).

    Args:
        X: Data matrix, shape (n, d).
        resp: Responsibilities, shape (n, K).

    Returns:
        (weights, means, covs): weights (K,), means (K, d),
        covs (K, d, d).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def em_gmm(X, K, seed=0, max_iter=100, tol=1e-6):
    """MML Sec. 11.2 (EM algorithm): fit a Gaussian mixture by EM.

    Initialisation: the K means are K data points chosen with
    np.random.default_rng(seed); every covariance starts as the overall
    sample covariance of X; the weights start uniform. Each iteration is
    an E-step followed by an M-step; the log-likelihood is recorded after
    each iteration, and EM stops when |ll_new - ll_old| < tol.

    Args:
        X: Data matrix, shape (n, d).
        K: Number of mixture components.
        seed: Seed for the initialisation.
        max_iter: Maximum number of EM iterations.
        tol: Convergence tolerance on the log-likelihood change.

    Returns:
        (weights, means, covs, loglik_history): weights (K,), means
        (K, d), covs (K, d, d), and the list of log-likelihoods, one per
        iteration run.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def log_likelihood_gmm(X, weights, means, covs):
    """MML Sec. 11.1 (Gaussian mixture model): log-likelihood.

    ll = sum_i log( sum_k w_k N(x_i | mu_k, Sigma_k) ), computed with a
    stable log-sum-exp.

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        The log-likelihood as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def sample_gmm(weights, means, covs, n, seed=0):
    """MML Sec. 11.1 (Gaussian mixture model): sample from a mixture.

    Each point first draws a component k with probability weights[k]
    (np.random.default_rng(seed)), then x ~ N(means[k], covs[k]).

    Args:
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).
        n: Number of points to sample.
        seed: Seed for the sampling.

    Returns:
        (X, labels): sampled points, shape (n, d), and component labels,
        shape (n,).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def bic_gmm(loglik, n, d, K):
    """MML Sec. 11.3 (model selection): BIC of a Gaussian mixture.

    BIC = -2 * loglik + n_params * log(n), with
    n_params = (K - 1) + K * d + K * d * (d + 1) / 2
    (weights, means, and symmetric covariances).

    Args:
        loglik: Maximised log-likelihood (float).
        n: Number of data points.
        d: Data dimension.
        K: Number of components.

    Returns:
        The BIC as a float.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def predict_gmm(X, weights, means, covs):
    """MML Sec. 11.1 (Gaussian mixture model): hard assignment.

    Each point is assigned to the component with the largest
    responsibility (argmax of the E-step responsibilities).

    Args:
        X: Data matrix, shape (n, d).
        weights: Mixture weights, shape (K,).
        means: Component means, shape (K, d).
        covs: Component covariances, shape (K, d, d).

    Returns:
        Labels, shape (n,), with entries in {0, ..., K - 1}.
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

def kmeans_initialisation(X, K, seed=0, n_iter=20):
    """MML Sec. 11.2 (EM algorithm): k-means (Lloyd) initialisation.

    The initial centres are K data points chosen with
    np.random.default_rng(seed); then n_iter Lloyd iterations run: assign
    each point to its nearest centre and move each centre to the mean of
    its assigned points (an empty cluster keeps its centre).

    Args:
        X: Data matrix, shape (n, d).
        K: Number of clusters.
        seed: Seed for the initial choice of centres.
        n_iter: Number of Lloyd iterations.

    Returns:
        Cluster centres (means), shape (K, d).
"""
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError

