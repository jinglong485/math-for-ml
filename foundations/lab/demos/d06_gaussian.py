"""Demo Ch. 6: Gaussian density vs the standard normal; sampling check."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import gaussian_pdf

if __name__ == "__main__":
    xs = np.linspace(-3, 3, 7)
    print("x:", xs)
    print("pdf (scratch):", [round(gaussian_pdf(float(v)), 4) for v in xs])
    ref = np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi)
    print("pdf (formula):", [round(v, 4) for v in ref])
    assert np.allclose([gaussian_pdf(float(v)) for v in xs], ref)
    rng = np.random.default_rng(0)
    s = rng.standard_normal(20000)
    print("sample mean =", float(np.mean(s)), " std =", float(np.std(s)))
    assert abs(float(np.mean(s))) < 0.05 and abs(float(np.std(s)) - 1.0) < 0.05
    print("check: OK")
