"""
Assignment F06 -- Probability & Distributions (MML Chapter 6).

Rules: no numpy.linalg (or scipy). Determinants/inverses for the
multivariate Gaussian are computed by own Gaussian elimination.
"""
import numpy as np


def gaussian_pdf(x, mu=0.0, sigma=1.0):
    """Return the univariate Gaussian density at x.

    MML Sec. 6.5: p(x) = (2 pi sigma^2)^(-1/2)
    exp(-(x - mu)^2 / (2 sigma^2)).

    Args:
        x: float. mu: mean. sigma: standard deviation, must be > 0.
    Returns:
        float: the density.
    Raises:
        ValueError: if sigma <= 0.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def multivariate_gaussian_pdf(x, mu, cov):
    """Return the multivariate Gaussian density at x.

    MML Sec. 6.5: p(x) = (2 pi)^(-k/2) det(Sigma)^(-1/2)
    exp(-0.5 (x - mu)^T Sigma^{-1} (x - mu)).

    Args:
        x: (k,) array-like. mu: (k,) array-like. cov: (k x k) SPD array-like.
    Returns:
        float: the density.
    Raises:
        ValueError: if cov is not square or not SPD.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def gaussian_log_pdf(x, mu, sigma):
    """Return log p(x) for a univariate Gaussian.

    MML Sec. 6.5: log p(x) = -0.5 log(2 pi sigma^2)
    - (x - mu)^2 / (2 sigma^2).

    Args:
        x: float. mu: mean. sigma: standard deviation, must be > 0.
    Returns:
        float: the log-density.
    Raises:
        ValueError: if sigma <= 0.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def sample_gaussian(mu, sigma, n, seed=0):
    """Draw n samples from N(mu, sigma^2).

    MML Sec. 6.5 (Gaussian sampling).

    Args:
        mu: mean. sigma: standard deviation, must be > 0. n: number of
        samples. seed: RNG seed.
    Returns:
        (n,) float array of samples.
    Raises:
        ValueError: if sigma <= 0.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def beta_posterior(alpha, beta, successes, trials):
    """Return the Beta posterior parameters after binomial data.

    MML Sec. 6.7/8.1 (conjugate prior): prior Beta(alpha, beta) and
    `successes` successes in `trials` trials give
    Beta(alpha + successes, beta + trials - successes).

    Args:
        alpha, beta: prior parameters (> 0). successes: observed successes.
        trials: number of trials.
    Returns:
        (a_post, b_post): posterior Beta parameters.
    Raises:
        ValueError: if parameters are invalid or successes > trials.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def log_sum_exp(a):
    """Return log(sum_i exp(a_i)) computed stably.

    MML Sec. 6.5/6.6 (numerically stable log-sum-exp):
    m + log(sum_i exp(a_i - m)), m = max(a).

    Args:
        a: 1-D array-like.
    Returns:
        float: log(sum exp(a)).
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def kl_gaussian_1d(mu1, sig1, mu2, sig2):
    """Return KL(N(mu1, sig1^2) || N(mu2, sig2^2)).

    MML Sec. 6.6: KL = log(sig2/sig1)
    + (sig1^2 + (mu1 - mu2)^2) / (2 sig2^2) - 1/2.

    Args:
        mu1, sig1: mean/std of the first Gaussian. mu2, sig2: second.
    Returns:
        float: the KL divergence (nats).
    Raises:
        ValueError: if either sigma <= 0.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def empirical_mean_cov(X):
    """Return the empirical mean and unbiased sample covariance of rows.

    MML Sec. 6.4 (mean and covariance): cov = (X - mean)^T (X - mean)/(n-1).

    Args:
        X: (n x d) array-like, one sample per row.
    Returns:
        (mean, cov): mean is (d,), cov is (d x d) with divisor n - 1.
    Raises:
        ValueError: if there are fewer than 2 samples.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError


def change_of_variables_logpdf(logp_x, x, a, b):
    """Return log p_Y(y) for Y = a X + b, given log p_X(x).

    MML Sec. 6.3 (change of variables): p_Y(y) = p_X(x) / |a|,
    so log p_Y = logp_x - log|a|, where x = (y - b) / a is the pre-image
    (the caller supplies logp_x already evaluated at that x).

    Args:
        logp_x: float, log p_X(x). x: float, the pre-image point (unused
        except for documentation; the density value is given). a: scale.
        b: shift (does not affect the density).
    Returns:
        float: log p_Y(a x + b).
    Raises:
        ValueError: if a == 0.
    """
    # TODO: implement this function, then delete the next line.
    raise NotImplementedError
