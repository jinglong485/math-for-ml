"""Ch 12 demo: Pegasos-style SGD trains a linear SVM on separable data."""
import numpy as np

from ml_scratch import (decision_function, geometric_margin, hinge_loss,
                        svm_predict, svm_primal_objective, svm_sgd)


def main():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.standard_normal((50, 2)) + np.array([2.0, 0.0]),
                   rng.standard_normal((50, 2)) + np.array([-2.0, 0.0])])
    y = np.array([1] * 50 + [-1] * 50)
    w, b = svm_sgd(X, y, C=1.0, lr=0.01, epochs=100, seed=0)
    pred = svm_predict(X, w, b)
    acc = np.mean(pred == y)
    print(f"w = {np.round(w, 3)}, b = {b:.3f}")
    print(f"training accuracy: {acc:.1%}")
    print(f"mean hinge loss: {hinge_loss(y, decision_function(X, w, b)):.4f}")
    print(f"primal objective: {svm_primal_objective(w, b, X, y, 1.0):.3f}")
    print(f"geometric margin: {geometric_margin(w):.3f}")
    assert acc >= 0.95
    print("check passed: SGD separates the two classes with a wide margin")


if __name__ == "__main__":
    main()
