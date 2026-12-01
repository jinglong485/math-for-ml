# Study Guide — Mathematics for Machine Learning

How to work through this repo, in order. Read the book chapter, read the
note in `notes/`, run the lab demos, then do the assignment until
`python grade.py` is green. Do not skip ahead in the Foundations course:
later assignments import earlier ones.

## Suggested order and time

| Step | Read | Do | Est. time |
|---|---|---|---|
| 0 | Ch. 1 Introduction (reading only) | — | 1–2 h |
| 1 | Ch. 2 Linear Algebra | F02 + lab demos d02_* | 6–8 h |
| 2 | Ch. 3 Analytic Geometry | F03 + lab demos d03_* | 5–7 h |
| 3 | Ch. 4 Matrix Decompositions | F04 + lab demos d04_* | 7–9 h |
| 4 | Ch. 5 Vector Calculus | F05 + lab demos d05_* | 6–8 h |
| 5 | Ch. 6 Probability & Distributions | F06 + lab demos d06_* | 6–8 h |
| 6 | Ch. 7 Continuous Optimization | F07 + lab demos d07_* | 5–7 h |
| 7 | Ch. 8 When Models Meet Data | M08 + lab demos d08_* | 4–6 h |
| 8 | Ch. 9 Linear Regression | M09 + lab demos d09_* | 6–8 h |
| 9 | Ch. 10 PCA | M10 + lab demos d10_* | 5–7 h |
| 10 | Ch. 11 Gaussian Mixture Models | M11 + lab demos d11_* | 6–8 h |
| 11 | Ch. 12 Support Vector Machines | M12 + lab demos d12_* | 6–8 h |

Total: roughly 60–80 hours of focused work, plus reading time. Spread over
8–12 weeks at 6–8 hours/week this is a comfortable pace; 4–6 weeks if you
push. The Foundations course (steps 1–6) is the prerequisite for everything
else — do not start Part II until F02–F04 are solid, because PCA, GMM and
SVM all reuse eigendecomposition, SVD and Gaussian machinery.

## How to work an assignment

1. Read the chapter and the note in `notes/chXX_*.md`.
2. Run the lab demos for that chapter (`python run_demos.py` in the lab
   folder, or run a single demo) and read `foundations_scratch.py` /
   `ml_scratch.py` — the lab code shows the algorithms working, with
   checks against `numpy.linalg`.
3. Open the assignment file, read every docstring (the docstring is the
   specification), and implement one function at a time.
4. Run `python grade.py f02` (or `m09`, …) after each function. A test that
   fails with a wrong *value* is a bug in your maths; a test that fails
   with a shape error is usually a transpose.
5. Use the lab's numerical-gradient check (F05) to debug derivatives, and
   finite-difference / `numpy.linalg` comparisons in a scratch script to
   debug decompositions.
6. Commit and push when an assignment is green — the progress page updates
   and the history chart fills in.

## Rules (short version)

- **Foundations:** no `numpy.linalg`, no `scipy`, no `sklearn`/`torch`/`jax`
  inside `foundations_assignments/`. Implement everything from scratch.
  In F02, `dot` and `matmul` must use loops (no `@`, `np.dot`, …).
- **Machine learning:** `numpy.linalg` is allowed; `sklearn`/`scipy`/
  `torch`/`jax` are not, and neither is the lab's `ml_scratch` module.
- Do not edit the tests. If a test seems wrong, re-read the docstring.
- The reference solutions are kept locally in a gitignored backup archive
  (`solutions.zip`). Look at them only *after* you have a working solution
  of your own (or after being stuck for a day) — and never commit them.

## If you get stuck

- F02/F04: print the matrix after each elimination step; most bugs are a
  missing pivot swap or an off-by-one in the RREF.
- F04 SVD: check $U\Sigma V^\top = A$ and $U^\top U = I$ separately — the
  first failing tells you whether the values or the vectors are wrong.
- F05: gradient-check with central differences before trusting any
  analytic gradient.
- M11 EM: if the log-likelihood goes *down*, the M-step is wrong; if a
  covariance becomes singular, the regularisation is missing.
- M12 SGD: if the loss does not fall, the learning rate is usually 10×
  too large (or the labels are 0/1 instead of −1/+1).
