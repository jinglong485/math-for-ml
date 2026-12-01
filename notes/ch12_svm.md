# Chapter 12 — Classification with Support Vector Machines (MML, Part II)

Original summary notes. For the full text, see the official book:
https://mml-book.github.io/ (free PDF for personal use).

## Key definitions

- **Separating hyperplanes.** A hyperplane $\{x:w^\top x+b=0\}$ separates
  classes if $y_i(w^\top x_i+b)>0$ for all $i$ ($y_i\in\{-1,+1\}$). The
  geometric margin is the distance from the hyperplane to the closest point.
- **Primal SVM.** Maximise the margin, equivalently minimise
  $\tfrac12\|w\|^2 + C\sum_i \max(0,1-y_i(w^\top x_i+b))$ — the hinge loss
  penalises points inside the margin or on the wrong side. $C$ trades margin
  width against training errors. Support vectors are the points with
  non-zero loss / on the margin.
- **Dual SVM.** With Lagrange multipliers $\alpha_i\ge0$,
  maximise $\sum_i\alpha_i-\tfrac12\sum_{ij}\alpha_i\alpha_j y_i y_j
  x_i^\top x_j$ subject to $\sum_i\alpha_i y_i=0$, $0\le\alpha_i\le C$.
  The solution is sparse: only support vectors have $\alpha_i>0$, and
  $w=\sum_i\alpha_i y_i x_i$.
- **Kernels.** The dual only needs inner products $x_i^\top x_j$, so replace
  them by $k(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle$ for a feature map
  $\phi$ — linear, polynomial $(x^\top z+c)^d$, RBF
  $\exp(-\gamma\|x-z\|^2)$. The kernel trick gives non-linear decision
  boundaries without ever computing $\phi$.

## Worked example

Points $(1,0),y=+1$ and $(-1,0),y=-1$: the max-margin hyperplane is
$x=0$ ($w=(1,0), b=0$), margin $2/\|w\|=2$, both points are support vectors
with $\alpha_1=\alpha_2=1/2$. Move a point closer and the margin shrinks.

## Common pitfalls

- Forgetting to scale features: the margin is Euclidean, so a feature
  measured in thousands dominates one measured in tenths.
- $C$ too large $\to$ overfitting to outliers; $C$ too small $\to$
  underfitting.
- Hinge loss is not differentiable at $y(w^\top x+b)=1$ — use a subgradient
  (0 on one side, $-y\,x$ on the other), as the SGD assignment does.
- The dual objective needs the *kernel* matrix, not the raw $X$ — with an
  RBF kernel the "support vectors" live in feature space.

## Assignment coverage (M12, `m12_svm.py`)

| MML section | Functions |
|---|---|
| 12.1 Separating hyperplanes | `decision_function`, `svm_predict`, `geometric_margin` |
| 12.2 Primal SVM | `hinge_loss`, `svm_primal_objective`, `svm_sgd` |
| 12.3 Dual SVM | `dual_objective`, `support_vectors` |
| 12.4 Kernels | `kernel_matrix` |
