
import sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so "import week01" works from any working directory


def find_data():
    
    if len(sys.argv) > 1:
        return sys.argv[1]
    id_ = os.path.basename(HERE).replace("_Week01", "")
    for p in (os.path.join(HERE, id_ + ".npz"),
              os.path.join(HERE, "..", "..", "..", "Assignments", "Week01", "data", id_ + ".npz")):
        if os.path.exists(p):
            return p
    sys.exit("Data file not found. Usage: python <script>.py path/to/<ID>.npz")

from week01 import design_matrix, fit_bar

D = np.load(find_data())
x = D["x"].astype(float)
d, L = float(D["d"]), float(D["L"])
area, current, noise = float(D["area"]), float(D["current"]), float(D["noise_std"])
J = current / area

# truth = offset fit on the real data
fit = fit_bar(x, D["v"].astype(float), d, L, current, area, offset=True)
theta = np.array([1 / fit["sigma1"], 1 / fit["sigma2"], fit["v0"]])
v_true = design_matrix(x, d, L, J, offset=True) @ theta

rng = np.random.default_rng(0)
N = 500


def spread(s):
    est = np.empty(N)
    for k in range(N):
        v = v_true + rng.normal(0.0, s, size=x.size)
        est[k] = fit_bar(x, v, d, L, current, area, offset=True)["sigma1"]
    return est.std(ddof=1), est.mean()


s1, m1 = spread(noise)
s2, m2 = spread(2 * noise)
print(f"truth sigma1 = {fit['sigma1']:.6g}")
print(f"noise_std   : std(sigma1-hat) = {s1:.6g}  (mean {m1:.6g})")
print(f"2*noise_std : std(sigma1-hat) = {s2:.6g}  (mean {m2:.6g})")
print(f"ratio = {s2/s1:.3f}")
