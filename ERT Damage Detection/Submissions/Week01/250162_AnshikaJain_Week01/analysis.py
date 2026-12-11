"""Runs Parts C and D for 250162_AnshikaJain. Usage: python analysis.py [path.npz]"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, solve_normal, solve_lstsq, fit_bar

path = sys.argv[1] if len(sys.argv) > 1 else "250162_AnshikaJain.npz"
D = np.load(path)
x, v = D["x"], D["v"]
d, L, area, I, ns = (float(D[k]) for k in ("d", "L", "area", "current", "noise_std"))
J = I / area

def resid_plot(res, title, fname):
    plt.figure(figsize=(6, 3.5))
    plt.axhspan(-ns*1e3, ns*1e3, color="0.9", label="±noise_std")
    plt.plot(x*100, res*1e3, "o", color="C3")
    plt.axhline(0, color="k", lw=.8)
    plt.axvline(d*100, color="k", ls=":", label="x = d")
    plt.xlabel("x [cm]"); plt.ylabel("residual [mV]"); plt.title(title)
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()

rms = lambda r: float(np.sqrt(np.mean(r**2)))

# C1 / C2: no offset
f2 = fit_bar(x, v, d, L, I, area, offset=False)
A2 = design_matrix(x, d, L, J, offset=False)
r2 = v - A2 @ solve_lstsq(A2, v)
resid_plot(r2, "Residuals, 2-parameter fit (no offset)", "figures/residuals_2param.png")

# C3: offset
f3 = fit_bar(x, v, d, L, I, area, offset=True)
A3 = design_matrix(x, d, L, J, offset=True)
th3 = solve_lstsq(A3, v)
r3 = v - A3 @ th3
resid_plot(r3, "Residuals, 3-parameter fit (with offset v0)", "figures/residuals_3param.png")
assert np.allclose(solve_normal(A3, v), th3)

# C4: sklearn defaults on offset=False matrix
m = LinearRegression().fit(A2, v)
sk = dict(sigma1=1/m.coef_[0], sigma2=1/m.coef_[1], intercept=m.intercept_)

# E-fields (offset fit)
E1, E2 = J/f3["sigma1"], J/f3["sigma2"]

# Part D: simulation, truth = offset fit
def sim(noise, n=500, seed=0):
    rng = np.random.default_rng(seed)
    truth = A3 @ th3
    s1 = []
    for _ in range(n):
        vv = truth + rng.normal(0, noise, x.size)
        s1.append(fit_bar(x, vv, d, L, I, area, offset=True)["sigma1"])
    return float(np.std(s1))
sd1, sd2 = sim(ns), sim(2*ns)

out = dict(
    sigma1_2param=f2["sigma1"], sigma2_2param=f2["sigma2"],
    sigma1=f3["sigma1"], sigma2=f3["sigma2"], v0=f3["v0"],
    residual_rms_3param=rms(r3),
    sigma1_sklearn=float(sk["sigma1"]), sigma2_sklearn=float(sk["sigma2"]),
    E1=E1, E2=E2)
json.dump(out, open("answers.json", "w"), indent=2)

print(json.dumps(out, indent=2))
print("noise_std", ns, "J", J, "d", d, "n", x.size)
print("2param residual RMS [mV]", rms(r2)*1e3, " 3param RMS [mV]", rms(r3)*1e3)
print("2param residual max/min [mV] and x at those:", r2.max()*1e3, x[r2.argmax()], r2.min()*1e3, x[r2.argmin()])
print("sklearn intercept", sk["intercept"])
print("n probes left/right of d:", (x<d).sum(), (x>=d).sum())
print("mean resid 2param left/right [mV]", r2[x<d].mean()*1e3, r2[x>=d].mean()*1e3)
print("std sigma1 sim: noise", sd1, " 2x noise", sd2, " ratio", sd2/sd1)
print("2param resid sign by x:", np.round(r2*1e3,1))
print("3param resid:", np.round(r3*1e3,1))
