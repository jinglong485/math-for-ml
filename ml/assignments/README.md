# Machine Learning — Coding Assignments

Five assignments that build, in NumPy and from scratch, the machine learning
of Deisenroth, Faisal & Ong, *Mathematics for Machine Learning* (Chapters
8–12): models and data, maximum likelihood, cross-validation and model
selection, linear and Bayesian regression, principal component analysis,
Gaussian mixture models and EM, and support vector machines. The full handout
is `ASSIGNMENTS.md` in this folder.

## Setup

```bash
python -m pip install -r requirements.txt     # numpy, pytest (matplotlib optional)
```

## Layout

```
ml_assignments/              <- YOUR CODE: fill in everything marked TODO
    m08_models_data.py           M08  models meet data, MLE, CV, AIC/BIC      (15 points)
    m09_linear_regression.py     M09  OLS, ridge, Bayesian regression         (25 points)
    m10_pca.py                   M10  PCA, dual PCA, reconstruction           (20 points)
    m11_gmm.py                   M11  Gaussian mixtures, EM, BIC              (20 points)
    m12_svm.py                   M12  hinge loss, kernels, SVM by SGD        (20 points)
tests/                       <- the test suite (do not edit)
grade.py                     <- runs the tests and prints your score
```

## Running the tests

```bash
python grade.py              # score for all five assignments
python grade.py m10          # only Assignment M10
python grade.py m11 -v       # Assignment M11 with full failure messages

pytest tests/test_m09_linear_regression.py -x    # stop at the first failure
pytest -k pca -v                                # only tests whose name contains "pca"
```

A fresh copy scores 0 / 100 with every test reported as "not done".
The whole suite runs in a few seconds once everything is implemented.

## The rules

* **NumPy only.** `numpy.linalg` (solve, inv, slogdet, cholesky, eigh, ...)
  is allowed. No `jax`, `torch`, `tensorflow`, `autograd`, `scipy`,
  `sklearn`, and not the Lab Manual's `ml_scratch` module: the tests read your
  source code and fail on those imports.
* **Every estimator is derived by hand.** The tests compare your answers
  with closed-form references computed by their own independent code.
* **Data matrices have one example per row.** A weight vector `w` for a
  regression has length `d + 1`, with `w[0]` the intercept, unless a
  docstring says otherwise; `design_matrix` adds the intercept column.
* A test file's `test_no_forbidden_imports` waits until every function of
  that assignment is implemented, then checks the imports.
* You may add private helper functions (names starting with `_`).
* Do not edit the tests. If a test seems wrong, re-read the docstring of the
  function: the docstrings are the specification.

## Suggested order and reading

| Assignment | Textbook chapter | Lab demos (`../lab/demos/`) |
|---|---|---|
| M08 | Ch. 8 | `d08_*` |
| M09 | Ch. 9 | `d09_*` |
| M10 | Ch. 10 | `d10_*` |
| M11 | Ch. 11 | `d11_*` |
| M12 | Ch. 12 | `d12_*` |

Do M08 first: its train/test split and cross-validation are the tools you
will use to judge everything else.
