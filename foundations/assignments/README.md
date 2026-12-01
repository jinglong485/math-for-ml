# Foundations — Coding Assignments

Six assignments that build, from scratch, the linear algebra, analytic
geometry, matrix decompositions, vector calculus, probability and
continuous optimisation of Part I (Chapters 2–7) of *Mathematics for
Machine Learning* (Deisenroth, Faisal & Ong). The full handout is
`ASSIGNMENTS.md` in this folder.

## Setup

```bash
python -m pip install -r requirements.txt     # numpy, pytest (matplotlib optional)
```

## Layout

```
foundations_assignments/  <- YOUR CODE: fill in the functions marked TODO
    f02_linear_algebra.py       F02  linear algebra            (15 points)
    f03_analytic_geometry.py    F03  analytic geometry         (15 points)
    f04_matrix_decompositions.py F04 matrix decompositions     (20 points)
    f05_vector_calculus.py      F05  vector calculus           (20 points)
    f06_probability.py          F06  probability & distributions (15 points)
    f07_optimization.py         F07  continuous optimization   (15 points)
tests/                  <- the test suite (do not edit)
grade.py                <- runs the tests and prints your score
```

## Running the tests

```bash
python grade.py              # score for all six assignments
python grade.py f03          # only Assignment 3
python grade.py f04 -v       # Assignment 4 with full failure messages

pytest tests/test_f02_linear_algebra.py -x   # stop at the first failure
pytest -k jacobi -v                          # only tests whose name contains "jacobi"
```

A fresh copy scores 0 / 100 with every test reported as "not done".

## The rules

* **No `numpy.linalg` and no `scipy`** inside `foundations_assignments/`.
  The tests check your source code and also make every `numpy.linalg`
  function raise an error while your code runs. Implement Gaussian
  elimination (partial pivoting), RREF, Gram-Schmidt, Jacobi
  eigendecomposition, Cholesky and the SVD (via eigendecomposition of
  `A^T A`) from scratch.
* In F02, `dot` and `matmul` must not use `@`, `np.dot`, `np.matmul`, ... .
  From F03 on, `@` is allowed.
* Later assignments may (and should) reuse your earlier ideas, e.g. the
  elimination solver from F02 inside Newton's method or the KKT system.
  Each file is self-contained enough to import on its own. Do the
  assignments in order.
* Do not edit the tests. If a test seems wrong, re-read the docstring of the
  function: the docstrings are the specification.
