"""Produces all numbers and figures for Week 1. Run from your submission folder:
    python run_week01.py
Set RUN_PART_D = True only AFTER predictions.md is committed.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, solve_lstsq, fit_bar

ID = "250385_GarvitAgrawal"
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "..", "..", "Assignments", "Week01", "data", f"{ID}.npz")
RUN_PART_D = True
os.chdir(HERE)
os.makedirs("figures", exist_ok=True)

D = np.load(PATH)
x, v = D["x"], D["v"]
d, L = float(D["d"]), float(D["L"])
area, I = float(D["area"]), float(D["current"])
noise = float(D["noise_std"])
J = I / area
print(f"N={len(x)}, d={d}, L={L}, A={area}, I={I}, J={J:.6g} A/m^2, noise_std={noise:.4g} V")


def predict(fit, offset):
    th = [1 / fit["sigma1"], 1 / fit["sigma2"]] + ([fit["v0"]] if offset else [])
    return design_matrix(x, d, L, J, offset=offset) @ np.array(th)


def residual_plot(r_mV, fname, title):
    o = np.argsort(x)
    plt.figure(figsize=(7, 4))
    plt.plot(x[o], r_mV[o], "o-", ms=4)
    plt.axhline(0, color="k", lw=0.8)
    plt.axvline(d, color="r", ls="--", label=f"interface x = d = {d} m")
    plt.axhspan(-noise * 1e3, noise * 1e3, color="gray", alpha=0.2, label="±noise_std")
    plt.xlabel("x [m]"); plt.ylabel("residual $v_i - \\hat v_i$ [mV]"); plt.title(title)
    plt.legend(); plt.tight_layout(); plt.savefig(f"figures/{fname}", dpi=150); plt.close()


# ---- C1: 2-parameter fit (offset=False must be passed explicitly: default is True) ----
f2 = fit_bar(x, v, d, L, I, area, offset=False)
r2 = v - predict(f2, offset=False)
rms2 = float(np.sqrt(np.mean(r2 ** 2)))
residual_plot(r2 * 1e3, "residuals_2param.png", "Residuals, no offset (2 parameters)")
print("\n[C1] no offset: sigma1=%.6g S/m  sigma2=%.6g S/m  RMS=%.4g mV"
      % (f2["sigma1"], f2["sigma2"], rms2 * 1e3))

# ---- C2: numbers to describe the pattern ----
r2mV, left = r2 * 1e3, x < d
print("[C2] mean residual: x<d %.3f mV, x>=d %.3f mV" % (r2mV[left].mean(), r2mV[~left].mean()))
print("     min / max residual = %.3f / %.3f mV;  RMS / noise_std = %.2f" % (r2mV.min(), r2mV.max(), rms2 / noise))
print("     residual at probe nearest x=0: %.3f mV, nearest x=L: %.3f mV"
      % (r2mV[np.argmin(x)], r2mV[np.argmax(x)]))
s = np.sign(r2mV[np.argsort(x)])
print("     sign changes along x: %d of %d (random noise ~ %d)" % (np.sum(s[1:] != s[:-1]), len(x) - 1, (len(x) - 1) // 2))

# ---- C3: 3-parameter fit ----
f3 = fit_bar(x, v, d, L, I, area, offset=True)
r3 = v - predict(f3, offset=True)
rms3 = float(np.sqrt(np.mean(r3 ** 2)))
residual_plot(r3 * 1e3, "residuals_3param.png", "Residuals, with offset $v_0$ (3 parameters)")
print("\n[C3] offset: sigma1=%.6g  sigma2=%.6g  v0=%.6g V (%.4g mV)  RMS=%.4g mV  RMS/noise_std=%.3f"
      % (f3["sigma1"], f3["sigma2"], f3["v0"], f3["v0"] * 1e3, rms3 * 1e3, rms3 / noise))
r3s = np.sign(r3[np.argsort(x)])
print("     sign changes along x: %d of %d" % (np.sum(r3s[1:] != r3s[:-1]), len(x) - 1))

# ---- C4: scikit-learn, default settings, on the no-offset design matrix ----
lr = LinearRegression()
lr.fit(design_matrix(x, d, L, J, offset=False), v)
s1_sk, s2_sk = float(1 / lr.coef_[0]), float(1 / lr.coef_[1])
print("\n[C4] sklearn: sigma1=%.6g  sigma2=%.6g  intercept=%.6g V   params=%s"
      % (s1_sk, s2_sk, lr.intercept_, lr.get_params()))

E1, E2 = J / f3["sigma1"], J / f3["sigma2"]
print("\nE1=%.6g V/m  E2=%.6g V/m  E2/E1=%.5g  sigma1/sigma2=%.5g" % (E1, E2, E2 / E1, f3["sigma1"] / f3["sigma2"]))

answers = {
    "sigma1_2param": f2["sigma1"], "sigma2_2param": f2["sigma2"],
    "sigma1": f3["sigma1"], "sigma2": f3["sigma2"], "v0": f3["v0"],
    "residual_rms_3param": rms3,
    "sigma1_sklearn": s1_sk, "sigma2_sklearn": s2_sk,
    "E1": E1, "E2": E2,
}
with open("answers.json", "w") as fh:
    json.dump(answers, fh, indent=2)
print("\nWrote answers.json and figures/.")

# ---- Part D: Monte Carlo (only after predictions.md is committed) ----
if RUN_PART_D:
    rng = np.random.default_rng(0)
    v_true = predict(f3, offset=True)

    def mc(sd, n=500):
        return np.array([fit_bar(x, v_true + rng.normal(0, sd, x.shape), d, L, I, area, offset=True)["sigma1"]
                         for _ in range(n)])

    a, b = mc(noise), mc(2 * noise)
    print("\n[D] std(sigma1_hat): noise_std -> %.5g S/m, 2*noise_std -> %.5g S/m, ratio = %.3f"
          % (a.std(ddof=1), b.std(ddof=1), b.std(ddof=1) / a.std(ddof=1)))
    plt.figure(figsize=(7, 4))
    plt.hist(a, bins=40, alpha=0.6, label="noise_std")
    plt.hist(b, bins=40, alpha=0.6, label="2 × noise_std")
    plt.axvline(f3["sigma1"], color="k", ls="--", label="truth (offset fit)")
    plt.xlabel("$\\hat\\sigma_1$ [S/m]"); plt.ylabel("count"); plt.legend(); plt.tight_layout()
    plt.savefig("figures/monte_carlo_sigma1.png", dpi=150); plt.close()
