# Chapter 6 — Probability and Distributions (MML, Part I)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Probability space.** A sample space $\Omega$, a set of events, and a
  measure $P$ with $P(\Omega)=1$ and countable additivity.
- **Discrete and continuous variables.** PMFs sum to 1; PDFs integrate to 1,
  $P(a\le X\le b)=\int_a^b p(x)\,dx$. The CDF is $F(x)=P(X\le x)$.
- **Sum rule, product rule, Bayes.** $p(x)=\sum_y p(x,y)$,
  $p(x,y)=p(x\mid y)p(y)$, and
  $p(y\mid x)=p(x\mid y)p(y)/p(x)$ — posterior $\propto$ likelihood $\times$ prior.
- **Summary statistics and independence.** Mean, variance, covariance
  $\operatorname{Cov}[X,Y]=\mathbb{E}[(X-\mu_X)(Y-\mu_Y)]$.
  $X\!\perp\! Y$ iff $p(x,y)=p(x)p(y)$; independence implies zero
  covariance, not vice versa.
- **Gaussian.** $\mathcal{N}(\mu,\sigma^2)$ in 1-D;
  $\mathcal{N}(\mu,\Sigma)$ in $d$ dimensions with
  $p(x)\propto\exp(-\tfrac12(x-\mu)^\top\Sigma^{-1}(x-\mu))$.
  Marginals and conditionals of Gaussians are Gaussian; linear maps of
  Gaussians are Gaussian.
- **Conjugacy and the exponential family.** A Beta prior with a Bernoulli
  likelihood gives a Beta posterior; a Gaussian prior with a Gaussian
  likelihood gives a Gaussian posterior. Many distributions share the form
  $p(x\mid\theta)=h(x)\exp(\theta^\top\phi(x)-A(\theta))$.
- **Change of variables.** If $Y=g(X)$ with $g$ invertible,
  $p_Y(y)=p_X(g^{-1}(y))\cdot|\det J_{g^{-1}}(y)|$. In 1-D,
  $Y=aX+b$ gives $p_Y(y)=p_X((y-b)/a)/|a|$.

## Worked example

Beta prior $\mathrm{Beta}(2,2)$ (mean $1/2$), observe 8 successes in 10
trials: posterior is $\mathrm{Beta}(2+8,\,2+2)=\mathrm{Beta}(10,4)$,
posterior mean $10/14\approx0.71$. The data pull the mean up; the prior
keeps it away from the raw $0.8$.

## Common pitfalls

- Confusing $p(x)$ (a density, can exceed 1) with a probability.
- Using the MLE variance ($/n$) when you meant the unbiased one ($/(n-1)$).
- Forgetting the Jacobian determinant in a change of variables — densities
  transform, probabilities do not.
- Computing Gaussian densities directly instead of log-densities:
  $\exp(-800)$ underflows to 0; use `log_sum_exp` and log-PDFs.
- Zero covariance does not imply independence (except for Gaussians).

## Assignment coverage (F06, `f06_probability.py`)

| MML section | Functions |
|---|---|
| 6.1–6.2 Probability space, discrete/continuous | `gaussian_pdf`, `gaussian_log_pdf`, `sample_gaussian` |
| 6.3 Sum/product/Bayes | `beta_posterior` |
| 6.4 Summary statistics, independence | `empirical_mean_cov` |
| 6.5 Gaussian | `multivariate_gaussian_pdf` |
| 6.6 Conjugacy / exponential family | `beta_posterior` |
| 6.7 Change of variables | `change_of_variables_logpdf`, `log_sum_exp`, `kl_gaussian_1d` |
