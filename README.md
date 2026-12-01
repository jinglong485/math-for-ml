# Mathematics for Machine Learning

Two self-study courses with NumPy labs and auto-graded coding assignments,
covering **every chapter** of Deisenroth, Faisal & Ong,
*Mathematics for Machine Learning* (Cambridge University Press, 2020):

- **Part I — Foundations** (Ch. 2–7): linear algebra, analytic geometry,
  matrix decompositions, vector calculus, probability, optimization —
  every algorithm written from scratch, no `numpy.linalg`.
- **Part II — Machine Learning** (Ch. 8–12): models and data, linear
  regression, PCA, Gaussian mixtures, SVMs — with `numpy.linalg` allowed,
  but no `sklearn` / `scipy` / `torch`.

The book itself is **not** in this repo. It is free for personal use at
https://mml-book.github.io/ — get the PDF there. This repo has original
summary notes (`notes/`), lab code, and the assignments.

Every push to GitHub runs both test suites and publishes your scores to a
progress page on GitHub Pages.

<!-- After setup, replace <you> with your GitHub user name to show live score badges:
![Progress](https://img.shields.io/endpoint?url=https://<you>.github.io/math-for-ml/data/badge-total.json)
![Foundations](https://img.shields.io/endpoint?url=https://<you>.github.io/math-for-ml/data/badge-foundations.json)
![Machine learning](https://img.shields.io/endpoint?url=https://<you>.github.io/math-for-ml/data/badge-ml.json)
-->

## What is in here

```
notes/                         original summary notes, one per chapter (Ch. 2–12)
foundations/
  assignments/                 YOUR CODE for Part I (foundations_assignments/), its tests, grade.py
  lab/                         lab code (foundations_scratch.py and demos)
ml/
  assignments/                 YOUR CODE for Part II (ml_assignments/), tests, grade.py
  lab/                         lab code (ml_scratch.py and demos)
site/index.html                the progress page
tools/collect_scores.py        runs both test suites and writes the page's data
tools/score_plugin.py          pytest plugin that records each test result as JSON
tools/fingerprints.json        checksums of the original tests (the page shows if they changed)
.github/workflows/grade.yml    the automation: test, publish, check
STUDY_GUIDE.md                 suggested order and time estimates
```

Start with Chapter 1 (reading only, no code), then F02. See
`STUDY_GUIDE.md` for the full order. Each course's `ASSIGNMENTS.md`
(also in the assignments folder) explains the assignments and the rules.

## Coverage — every section of the book

Chapter 1 is reading only (no code). Everything else has an assignment:

| Book section | Assignment | Functions |
|---|---|---|
| 1 Introduction | — reading only | — |
| 2.1 Systems of linear equations | F02 | `solve_linear_system` |
| 2.2 Matrices | F02 | `matrix_inverse`, `matrix_rank` |
| 2.3 Solving systems of linear equations | F02 | `solve_linear_system`, `matrix_inverse` |
| 2.4 Vector spaces | F02 | `column_space_basis`, `null_space_basis` |
| 2.5 Linear independence | F02 | `is_in_span`, `coordinates_in_basis` |
| 2.6 Basis and rank | F02 | `column_space_basis`, `matrix_rank` |
| 2.7 Linear mappings | F02 | `coordinates_in_basis` |
| 2.8 Affine spaces | F02 | `is_affine_independent` |
| 3.1 Norms | F03 | `vector_norm` |
| 3.2 Inner products | F03 | `inner_product` |
| 3.3 Lengths and distances | F03 | `distance` |
| 3.4 Angles and orthogonality | F03 | `angle_between` |
| 3.5 Orthonormal basis | F03 | `gram_schmidt` |
| 3.6 Orthogonal complement | F03 | `orthogonal_complement_basis` |
| 3.7 Inner product of functions | F03 | `project_onto_subspace` (same geometry) |
| 3.8 Orthogonal projections | F03 | `project_onto_subspace` |
| 3.9 Rotations | F03 | `rotation_matrix_2d`, `rotation_matrix_3d` |
| 4.1 Determinant and trace | F04 | `determinant`, `matrix_trace` |
| 4.2 Eigenvalues and eigenvectors | F04 | `eigenvalues_symmetric`, `eigendecomposition_symmetric` |
| 4.3 Cholesky decomposition | F04 | `cholesky`, `solve_via_cholesky` |
| 4.4 Eigendecomposition | F04 | `eigendecomposition_symmetric` |
| 4.5 Singular value decomposition | F04 | `svd_from_scratch`, `matrix_condition_number` |
| 4.6 Matrix approximation | F04 | `low_rank_approximation` |
| 5.1 Differentiation of univariate functions | F05 | `numerical_gradient` |
| 5.2 Partial differentiation and gradients | F05 | `gradient_quadratic` |
| 5.3 Gradients of vector-valued functions | F05 | `numerical_jacobian`, `jacobian_tanh` |
| 5.4 Gradients of matrices | F05 | `gradient_quadratic`, `hessian_quadratic` |
| 5.5 Useful identities | F05 | `gradient_quadratic`, `gradient_logistic_loss` |
| 5.6 Backpropagation and autodiff | F05 | `backprop_affine` |
| 5.7 Higher-order derivatives | F05 | `hessian_quadratic` |
| 5.8 Linearization and multivariate Taylor | F05 | `taylor_second_order` |
| 6.1 Probability space | F06 | `gaussian_pdf`, `sample_gaussian` |
| 6.2 Discrete and continuous probabilities | F06 | `gaussian_pdf`, `multivariate_gaussian_pdf` |
| 6.3 Sum rule, product rule, Bayes | F06 | `beta_posterior` |
| 6.4 Summary statistics and independence | F06 | `empirical_mean_cov` |
| 6.5 Gaussian distribution | F06 | `multivariate_gaussian_pdf`, `gaussian_log_pdf` |
| 6.6 Conjugacy and exponential family | F06 | `beta_posterior` |
| 6.7 Change of variables | F06 | `change_of_variables_logpdf`, `log_sum_exp`, `kl_gaussian_1d` |
| 7.1 Gradient descent | F07 | `gradient_descent`, `gradient_descent_momentum`, `adam`, `newton_method`, `backtracking_line_search` |
| 7.2 Constrained optimization / Lagrange | F07 | `lagrange_equality_quadratic`, `projected_gradient_descent_box` |
| 7.3 Convex optimization | F07 | `is_positive_semidefinite` |
| 8.1 Data, models, and learning | M08 | `mean_squared_error`, `empirical_risk_regression` |
| 8.2 Empirical risk minimization | M08 | `empirical_risk_regression`, `cross_val_mse_linear` |
| 8.3 Parameter estimation | M08 | `mle_bernoulli`, `mle_gaussian` |
| 8.4 Probabilistic modeling and inference | M08 | `mle_gaussian` |
| 8.5 Directed graphical models | M08 | `chain_joint_probability` (chain factorisation only — see note) |
| 8.6 Model selection | M08 | `aic_bic`, `train_test_split`, `k_fold_indices` |
| 9.1 Problem formulation | M09 | `design_matrix`, `predict_linear` |
| 9.2 Parameter estimation | M09 | `ols_closed_form`, `ridge_closed_form`, `residual_sum_of_squares`, `r_squared` |
| 9.3 Bayesian linear regression | M09 | `bayesian_linear_regression_posterior`, `bayesian_predictive` |
| 9.4 MLE as orthogonal projection | M09 | `mle_as_projection` |
| 10.1 Problem setting | M10 | `centre_data`, `covariance_matrix` |
| 10.2 Maximum variance perspective | M10 | `pca_fit` |
| 10.3 Projection perspective | M10 | `pca_transform`, `pca_reconstruct`, `reconstruction_error` |
| 10.4 Eigenvector / low-rank approximations | M10 | `pca_fit` |
| 10.5 PCA in high dimensions | M10 | `pca_dual_fit` |
| 10.6 Key steps in practice | M10 | `explained_variance_ratio`, `choose_n_components` |
| 10.7 Latent variable perspective | M10 | reading only (see note) |
| 11.1 Gaussian mixture model | M11 | `sample_gmm`, `log_likelihood_gmm` |
| 11.2 Parameter learning via MLE | M11 | `log_likelihood_gmm`, `bic_gmm` |
| 11.3 EM algorithm | M11 | `e_step`, `m_step`, `em_gmm`, `predict_gmm` |
| 11.4 Latent-variable perspective | M11 | `kmeans_initialisation` |
| 12.1 Separating hyperplanes | M12 | `decision_function`, `svm_predict`, `geometric_margin` |
| 12.2 Primal SVM | M12 | `hinge_loss`, `svm_primal_objective`, `svm_sgd` |
| 12.3 Dual SVM | M12 | `dual_objective`, `support_vectors` |
| 12.4 Kernels | M12 | `kernel_matrix` |

Deliberate gaps: §8.5 is covered only as chain factorisation (general DAG
inference is reading-only); §10.7 latent-variable PCA is reading-only
(the EM view is covered in Ch. 11). §3.7 (inner product of functions) is
covered by the same projection geometry as §3.8, not by separate code.

---

## One-time setup (about 10 minutes)

You need **Git**, **Python 3.10 or newer**, and a free **GitHub account**.

### 1. Make this folder a Git repository

```bash
cd math-for-ml
git init
git add .
git commit -m "Initial commit"
git branch -M main
```

If Git asks who you are, run these once and commit again:

```bash
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
```

### 2. Create an empty repository on GitHub

Go to <https://github.com/new>:

- **Repository name:** `math-for-ml` (any name works; the page address uses it)
- **Public**: GitHub Pages on a free account only publishes from public
  repositories. Your code and scores will be visible to anyone who looks.
- Do **not** tick "Add a README", ".gitignore" or "license". The repository
  must be empty.

### 3. Push

```bash
git remote add origin https://github.com/<you>/math-for-ml.git
git push -u origin main
```

The first push asks you to sign in. A browser window (Git Credential Manager)
or a personal access token used as the password both work. GitHub Desktop
or `gh auth login` also work.

### 4. Turn on GitHub Pages

On GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.

### 5. Run the workflow once

Your push in step 3 already started the workflow, before Pages was switched on,
so that first run fails at **Configure Pages**. That is expected. Now:

**Actions → Grade and publish → Run workflow → Run workflow**

After a minute or two all three jobs are green. Your page is at

```
https://<you>.github.io/math-for-ml/
```

(the link is also shown on the run's summary page and under Settings → Pages).
A fresh repository shows 0 / 100 for both courses.

### 6. (Optional) Score badges

Edit the comment block near the top of this README: put your user name in
place of `<you>` and move the three badge lines out of the comment.

---

## Day-to-day

```bash
cd ml/assignments                 # or foundations/assignments
python -m pip install -r requirements.txt     # once
python grade.py m09                # work on an assignment until you are happy
cd ../..
git add -A
git commit -m "ML M09: Bayesian linear regression"
git push
```

- The **Actions** tab shows the run: yellow while it runs, then green or red.
  Each run's summary page has a score table.
- The page updates about a minute after the run finishes. If it looks stale,
  hard-refresh (Ctrl+Shift+R or Cmd+Shift+R).
- Commit messages appear on the page and in its chart's tooltips, so write
  ones you will want to read later.

### What the three jobs do

| Job | What it does | When it is red |
|---|---|---|
| **Run the tests** | Runs both test suites on a fresh Linux machine and computes the scores. Failing tests are normal while you work, so they never make this job fail. | Only if the tooling itself breaks. |
| **Publish the page** | Deploys `site/` with the new scores to GitHub Pages. | Pages is not set up (see Troubleshooting). |
| **Score did not go down** | Compares with your previous push. | A course's total dropped, e.g. an edit broke an assignment that used to pass. The page is still updated; the red ✗ is the alarm. |

### Where the history lives

The runner starts empty every time, so each run downloads `data/history.json`
from your live page, adds the new result and publishes it again. One point
per push; re-running the same commit replaces its point instead of adding a
new one. If you ever switch Pages off, the history starts again from zero.

### Preview the page on your computer

```bash
python tools/collect_scores.py          # from the repository root
python -m http.server -d site 8000      # then open http://localhost:8000
```

Local runs write `site/data/`, which Git ignores.

---

## The honor system

- The score comes from tests that live in your own repository. Nothing stops
  you from editing them, so the page shows a check for each course: "tests
  unchanged from the course release" or a warning if they differ.
- The reference solutions are **not** tracked by Git. Locally, they are kept
  as a gitignored backup archive (`solutions.zip`). Keep them out of Git:
  anything you commit to a public repository is visible to everyone.

## Troubleshooting

**"Get Pages site failed" or "Not Found" at Configure Pages.** Pages is not
switched on with the GitHub Actions source yet. Do step 4, then re-run the
workflow (step 5).

**Nothing happens after a push.** The workflow runs on the `main` branch only. `git branch` should show `* main`; if it shows `master`, run `git branch -M main`
 and `git push -u origin main`.

**The `.github` folder seems to be missing.** Folders starting with a dot are
hidden on macOS and Linux. `ls -a` shows it. It must be committed, or
there is no automation.

**"Branch is not allowed to deploy to github-pages".** Pages only accepts
deployments from the default branch. Make sure `main` is the default branch
(Settings → General).

**The repository is private and Pages is unavailable.** On a free account,
Pages needs a public repository. GitHub Pro allows private repositories, but
the page itself is still public.

**A test passes locally but fails on GitHub.** The workflow uses Python 3.12
on Linux with the latest NumPy. Check the failure message in the run log
(Actions → the run → Run the tests). Typical causes are a file you forgot to `git add`, or code that depends on your local folder layout.

**Cost.** GitHub Actions and Pages are free for public repositories.
