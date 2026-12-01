# Chapter 11 — Density Estimation with Gaussian Mixture Models (MML, Part II)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Gaussian mixture model.** $p(x)=\sum_{k=1}^K \pi_k\,\mathcal{N}(x\mid\mu_k,\Sigma_k)$,
  $\pi_k\ge0$, $\sum_k\pi_k=1$. A flexible density estimator: with enough
  components it can approximate many distributions.
- **Maximum likelihood.** The log-likelihood $\sum_n \log\sum_k \pi_k
  \mathcal{N}(x_n\mid\mu_k,\Sigma_k)$ has no closed form — the log of a sum
  blocks direct differentiation.
- **EM algorithm.** Introduce latent assignments $z_n\in\{1,\dots,K\}$.
  E-step: responsibilities
  $r_{nk}\propto\pi_k\mathcal{N}(x_n\mid\mu_k,\Sigma_k)$.
  M-step: re-estimate $\pi,\mu,\Sigma$ by weighted means/covariances.
  Each iteration increases (never decreases) the log-likelihood.
- **Latent-variable perspective.** The mixture is a model with an unobserved
  discrete variable; EM is the general recipe for latent-variable MLE
  (and the ancestor of variational inference).

## Worked example

Two 1-D Gaussians, $\mathcal{N}(0,1)$ and $\mathcal{N}(5,1)$, equal weights.
A point at $x=2.5$ has responsibility $1/2$ for each component; a point at
$x=0$ is almost entirely component 1. EM from a seeded initialisation
recovers means near $0$ and $5$ on synthetic data.

## Common pitfalls

- Singularities: a component collapsing onto a single point can make the
  likelihood infinite — regularise covariances ($+\epsilon I$), as the
  assignment does.
- Local optima: EM depends on initialisation; run it from several seeds
  and keep the best log-likelihood.
- Label switching: component labels are arbitrary; compare clusterings,
  not label numbers.
- Choosing $K$ by likelihood alone always favours more components — use
  BIC / held-out likelihood.

## Assignment coverage (M11, `m11_gmm.py`)

| MML section | Functions |
|---|---|
| 11.1 Gaussian mixture model | `sample_gmm`, `log_likelihood_gmm` |
| 11.2 Parameter learning via MLE | `log_likelihood_gmm`, `bic_gmm` |
| 11.3 EM algorithm | `e_step`, `m_step`, `em_gmm`, `predict_gmm` |
| 11.4 Latent-variable perspective | `kmeans_initialisation` (hard-assignment limit of EM) |
