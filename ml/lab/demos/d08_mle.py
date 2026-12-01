"""Ch 8 demo: maximum-likelihood estimation of Bernoulli and Gaussian parameters."""
import numpy as np

from ml_scratch import mle_bernoulli, mle_gaussian


def main():
    rng = np.random.default_rng(0)
    coin = rng.integers(0, 2, size=1000)  # fair coin, p = 0.5
    p_hat = mle_bernoulli(coin)
    print(f"Bernoulli MLE: p_hat = {p_hat:.3f} (true p = 0.5)")
    assert abs(p_hat - 0.5) < 0.05

    data = rng.standard_normal(1000) * 2.0 + 5.0
    mu, var = mle_gaussian(data)
    print(f"Gaussian MLE: mu_hat = {mu:.3f} (true 5), var_hat = {var:.3f} (true 4)")
    assert abs(mu - 5.0) < 0.2 and abs(var - 4.0) < 0.4
    print("check passed: MLE recovers the true parameters")


if __name__ == "__main__":
    main()
