"""Generates all results, figures and answers.json for Week 1 (run: python analysis.py)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, solve_normal, solve_lstsq, fit_bar

HERE = os.path.dirname(os.path.abspath(__file__))
# usage: python analysis.py [path/to/250218_AryanPal.npz]
DATA = sys.argv[1] if len(sys.argv) > 1 else "../../../Assignments/Week01/data/250218_AryanPal.npz"
D = np.load(DATA)
x, v = D["x"], D["v"]
d, L, area, I, s = float(D["d"]), float(D["L"]), float(D["area"]), float(D["current"]), float(D["noise_std"])
J = I / area
out = {}

def resid(offset, fit):
    A = design_matrix(x, d, L, J, offset=offset)
    th = np.array([1/fit["sigma1"], 1/fit["sigma2"]] + ([fit["v0"]] if offset else []))
    return v - A @ th

f2 = fit_bar(x, v, d, L, I, area, offset=False)
f3 = fit_bar(x, v, d, L, I, area, offset=True)
r2, r3 = resid(False, f2), resid(True, f3)
rms2, rms3 = np.sqrt(np.mean(r2**2)), np.sqrt(np.mean(r3**2))
print("2param", f2, "rms", rms2); print("3param", f3, "rms", rms3)
print("noise_std", s, "J", J)
print("r2 mV", np.round(r2*1e3, 2)); print("r2 mean", r2.mean()*1e3, "max|r|", np.abs(r2).max()*1e3)
print("r2 mean left/right of d", r2[x<d].mean()*1e3, r2[x>=d].mean()*1e3)
print("r3 mV", np.round(r3*1e3, 2)); print("r3 mean", r3.mean()*1e3)

# normal vs lstsq sanity
A3 = design_matrix(x, d, L, J, True)
print("normal vs lstsq diff", np.abs(solve_normal(A3, v)-solve_lstsq(A3, v)).max())

# C4 sklearn
A2 = design_matrix(x, d, L, J, False)
lr = LinearRegression().fit(A2, v)
print("sklearn default coef", lr.coef_, "intercept", lr.intercept_)
sk1, sk2 = 1/lr.coef_[0], 1/lr.coef_[1]
print("sklearn sigma", sk1, sk2)
lr0 = LinearRegression(fit_intercept=False).fit(A2, v)
print("sklearn fit_intercept=False sigma", 1/lr0.coef_[0], 1/lr0.coef_[1])

E1, E2 = J/f3["sigma1"], J/f3["sigma2"]
print("E1,E2", E1, E2, "E2/E1", E2/E1, "sigma1/sigma2", f3["sigma1"]/f3["sigma2"])

# figures
for name, r, title in [("residuals_2param", r2, "offset=False"), ("residuals_3param", r3, "offset=True")]:
    plt.figure(figsize=(6, 3.5))
    plt.axhline(0, color="gray", lw=.8)
    plt.plot(x, r*1e3, "o-")
    plt.axvline(d, color="r", ls="--", label="x = d")
    plt.axhspan(-s*1e3, s*1e3, color="g", alpha=.12, label="±noise_std")
    plt.xlabel("x [m]"); plt.ylabel("residual [mV]"); plt.title(f"Residuals, {title}")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(HERE, "figures", name+".png"), dpi=150); plt.close()

# Part D
def mc(noise, n=500, seed=0):
    rng = np.random.default_rng(seed)
    A = design_matrix(x, d, L, J, True)
    th = np.array([1/f3["sigma1"], 1/f3["sigma2"], f3["v0"]])
    clean = A @ th
    s1 = np.empty(n); r1 = np.empty(n)
    for i in range(n):
        vv = clean + rng.normal(0, noise, size=x.size)
        t = solve_lstsq(A, vv)
        s1[i] = 1/t[0]; r1[i] = t[0]
    return s1.std(ddof=1), r1.std(ddof=1)
a1, ra1 = mc(s); a2, ra2 = mc(2*s)
print("MC sigma1 std:", a1, "->", a2, "ratio", a2/a1, "| rho1 std", ra1, ra2, ra2/ra1)
# analytic
cov = s**2*np.linalg.inv(A3.T@A3); print("analytic rho1 std", np.sqrt(cov[0,0]), "sigma1 approx std", np.sqrt(cov[0,0])*f3["sigma1"]**2)
print("rho1", 1/f3["sigma1"], "rel err", np.sqrt(cov[0,0])*f3["sigma1"])

ans = {"sigma1_2param": f2["sigma1"], "sigma2_2param": f2["sigma2"],
       "sigma1": f3["sigma1"], "sigma2": f3["sigma2"], "v0": f3["v0"],
       "residual_rms_3param": float(rms3), "sigma1_sklearn": float(sk1), "sigma2_sklearn": float(sk2),
       "E1": float(E1), "E2": float(E2)}
json.dump({k: float(v_) for k, v_ in ans.items()}, open(os.path.join(HERE, "answers.json"), "w"), indent=2)
