"""Demo Ch. 6: Beta-Binomial conjugacy -- posterior after coin flips."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from foundations_scratch import beta_posterior

if __name__ == "__main__":
    a, b = beta_posterior(1.0, 1.0, successes=7, trials=10)
    print("prior Beta(1, 1); 7 heads in 10 flips -> posterior Beta(%g, %g)" % (a, b))
    print("posterior mean =", a / (a + b))
    assert (a, b) == (8.0, 4.0)
    assert abs(a / (a + b) - 8 / 12) < 1e-12
    a2, b2 = beta_posterior(2.0, 2.0, successes=0, trials=5)
    print("prior Beta(2, 2); 0 heads in 5 flips -> posterior Beta(%g, %g), mean %.3f" % (a2, b2, a2 / (a2 + b2)))
    assert (a2, b2) == (2.0, 7.0)
    print("check: OK")
