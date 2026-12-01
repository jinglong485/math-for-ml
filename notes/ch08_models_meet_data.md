# Chapter 8 — When Models Meet Data (MML, Part II)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Data, models, learning.** Data are observations; a model is a family
  of distributions / functions indexed by parameters; learning is choosing
  parameters (and a model class) from data.
- **Empirical risk minimization (ERM).** Pick $\theta$ minimising the
  average loss on the training data,
  $\hat\theta=\arg\min_\theta \frac1n\sum_i \ell(y_i, f_\theta(x_i))$.
  Training loss underestimates test loss — hence validation / cross-validation.
- **Parameter estimation.** Point estimators: maximum likelihood (maximise
  $p(\text{data}\mid\theta)$), MAP (maximise posterior), method of moments.
  MLE is often the same as minimising a loss (e.g. Gaussian noise $\to$ MSE).
- **Probabilistic modelling and inference.** Write the joint distribution,
  condition on what is observed, and read off predictions. Inference is
  computing posteriors / predictive distributions.
- **Directed graphical models.** A DAG where each node is a variable and
  parents are its direct causes: the joint factorises as
  $p(x_1,\dots,x_d)=\prod_i p(x_i\mid \text{parents}(x_i))$.
  A chain $X_1\to X_2\to X_3$ gives $p(x_1)p(x_2\mid x_1)p(x_3\mid x_2)$.
- **Model selection.** Compare models by held-out likelihood, cross-validation,
  or penalised criteria: AIC $=2k-2\log\hat L$, BIC $=k\log n-2\log\hat L$.
  BIC penalises complexity more heavily as $n$ grows.

## Worked example

Bernoulli data with 7 heads in 10 tosses: MLE $\hat p=0.7$. AIC/BIC for a
one-parameter Bernoulli vs a two-parameter alternative use $k=1$ vs $k=2$
with the same maximised log-likelihood — the simpler model wins unless the
extra parameter buys a lot of likelihood.

## Common pitfalls

- Selecting a model on the test set and then reporting test performance
  as if it were untouched — that is leakage.
- Confusing MLE (a point estimate) with the full posterior.
- Forgetting that ERM with a rich model class overfits: the training risk
  can go to zero while the true risk grows.
- Graphical-model factorisation: a node is independent of its
  non-descendants *given its parents*, not unconditionally.

## Assignment coverage (M08, `m08_models_data.py`)

| MML section | Functions |
|---|---|
| 8.1 Data, models, learning | `mean_squared_error`, `empirical_risk_regression` |
| 8.2 Empirical risk minimization | `empirical_risk_regression`, `cross_val_mse_linear` |
| 8.3 Parameter estimation | `mle_bernoulli`, `mle_gaussian` |
| 8.4 Probabilistic modelling / inference | `mle_gaussian` |
| 8.5 Directed graphical models | `chain_joint_probability` |
| 8.6 Model selection | `aic_bic`, `train_test_split`, `k_fold_indices` |

Coverage gap (deliberate): §8.5 is covered only as chain factorisation
functions — general DAG inference (d-separation, message passing) is
reading-only; it needs no NumPy code at this level.
