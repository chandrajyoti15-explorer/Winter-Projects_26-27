"""Reproduces answers.json and figures/ for Week 1 (Parts C and D).
Run from anywhere:  python run_analysis.py [path/to/ID.npz]
Default data path: ../../../Assignments/Week01/data/250361_DivyanshGarg.npz
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import week01 as w

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "..", "..", "..", "Assignments", "Week01", "data", "250361_DivyanshGarg.npz")
D = np.load(DATA)
x, v = D["x"], D["v"]
d, L, A, I, noise = (float(D[k]) for k in ("d", "L", "area", "current", "noise_std"))
J = I / A
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)

# ---- Part C: fits with and without offset, residual plots
fits = {}
for off in (False, True):
    f = w.fit_bar(x, v, d, L, I, A, offset=off)
    M = w.design_matrix(x, d, L, J, offset=off)
    theta = [1 / f["sigma1"], 1 / f["sigma2"]] + ([f["v0"]] if off else [])
    r = v - M @ np.array(theta)
    f["rms"] = float(np.sqrt(np.mean(r ** 2)))
    fits[off] = f
    print(f"offset={off}: sigma1={f['sigma1']:.4f} sigma2={f['sigma2']:.4f} "
          f"v0={f['v0']:.4f} V  residual RMS={1e3*f['rms']:.2f} mV (noise_std={1e3*noise:.2f} mV)")
    plt.figure(figsize=(6, 3.5))
    plt.axhline(0, color="gray", lw=0.5)
    plt.plot(x, 1e3 * r, "o")
    plt.axvline(d, color="r", ls="--", label="x = d")
    plt.xlabel("x [m]"); plt.ylabel("residual [mV]")
    plt.title(f"offset={off}, RMS = {1e3*f['rms']:.2f} mV")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "figures", f"residuals_offset_{off}.png"), dpi=150)
    plt.close()

# ---- C4: scikit-learn default on the no-offset design matrix
M2 = w.design_matrix(x, d, L, J, offset=False)
lr = LinearRegression().fit(M2, v)          # default fit_intercept=True
s1_sk, s2_sk = 1 / lr.coef_[0], 1 / lr.coef_[1]
lr0 = LinearRegression(fit_intercept=False).fit(M2, v)
print(f"sklearn default: sigma1={s1_sk:.4f} sigma2={s2_sk:.4f} intercept={lr.intercept_:.4f}")
print(f"sklearn fit_intercept=False: sigma1={1/lr0.coef_[0]:.4f} sigma2={1/lr0.coef_[1]:.4f}")

# ---- answers.json (SI units)
fo, fn = fits[True], fits[False]
answers = {
    "sigma1_2param": fn["sigma1"], "sigma2_2param": fn["sigma2"],
    "sigma1": fo["sigma1"], "sigma2": fo["sigma2"], "v0": fo["v0"],
    "residual_rms_3param": fo["rms"],
    "sigma1_sklearn": float(s1_sk), "sigma2_sklearn": float(s2_sk),
    "E1": J / fo["sigma1"], "E2": J / fo["sigma2"],
}
with open(os.path.join(HERE, "answers.json"), "w") as fh:
    json.dump(answers, fh, indent=2)
print("E1 =", answers["E1"], " E2 =", answers["E2"])

# ---- Part D: 500 fake datasets, truth = offset fit
rng = np.random.default_rng(0)
M3 = w.design_matrix(x, d, L, J, offset=True)
truth = M3 @ np.array([1 / fo["sigma1"], 1 / fo["sigma2"], fo["v0"]])
sd = {}
for k in (1, 2):
    est = [w.fit_bar(x, truth + rng.normal(0, k * noise, x.size), d, L, I, A, True)["sigma1"]
           for _ in range(500)]
    sd[k] = float(np.std(est, ddof=1))
    print(f"Part D: noise = {k} x noise_std -> std of sigma1_hat = {sd[k]:.5f}  (mean {np.mean(est):.4f})")
print("ratio sd(2x)/sd(1x) =", sd[2] / sd[1])
