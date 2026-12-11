"""Week 1: runs every fit, plot and simulation for report.md and answers.json.

Run from anywhere:  py run_week01.py
Outputs: figures/*.png and answers.json in this folder, numbers printed to the terminal.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from week01 import design_matrix, fit_bar

HERE = Path(__file__).resolve().parent
ERT = HERE.parents[2]  # .../ERT Damage Detection
DATA = ERT / "Assignments" / "Week01" / "data" / "250972_SamyakYadav.npz"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

D = np.load(DATA)
x, v = D["x"], D["v"]
d, L = float(D["d"]), float(D["L"])
area, current = float(D["area"]), float(D["current"])
noise_std = float(D["noise_std"])
J = current / area


def predict(x, fit):
    """Model voltages for a fit dict from fit_bar."""
    A = design_matrix(x, d, L, J, offset=True)
    return A @ np.array([1 / fit["sigma1"], 1 / fit["sigma2"], fit["v0"]])


def rms(r):
    return float(np.sqrt(np.mean(r ** 2)))


def residual_plot(res, title, fname):
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color="grey", lw=0.8)
    ax.axhspan(-noise_std * 1e3, noise_std * 1e3, color="tab:green", alpha=0.12,
               label=f"±noise_std = ±{noise_std * 1e3:.1f} mV")
    ax.plot(x[order] * 100, res[order] * 1e3, "o-", ms=5, lw=0.8)
    ax.axvline(d * 100, color="tab:red", ls="--", label=f"interface x = d = {d * 100:.2f} cm")
    ax.set_xlabel("probe position x [cm]")
    ax.set_ylabel("residual $v_i - \\hat v_i$ [mV]")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


print(f"N = {len(x)} probes, x in [{x.min():.4f}, {x.max():.4f}] m, d = {d}, L = {L}")
print(f"I = {current} A, A = {area} m^2, J = {J} A/m^2, noise_std = {noise_std} V")

# ---- C1: two-parameter fit (no offset) ----
fit2 = fit_bar(x, v, d, L, current, area, offset=False)
res2 = v - predict(x, fit2)
residual_plot(res2, "C1: residuals, 2-parameter fit (no offset)", "C1_residuals_2param.png")
in1, in2 = x < d, x >= d
print("\nC1 (offset=False):", fit2)
print(f"  residual RMS = {rms(res2) * 1e3:.3f} mV  ({rms(res2) / noise_std:.2f} x noise_std)")
print(f"  mean residual layer 1 = {res2[in1].mean() * 1e3:+.3f} mV (n={in1.sum()}), "
      f"layer 2 = {res2[in2].mean() * 1e3:+.3f} mV (n={in2.sum()})")
o = np.argsort(x)
print("  residuals by x [cm: mV]:",
      ", ".join(f"{xi * 100:.1f}:{ri * 1e3:+.1f}" for xi, ri in zip(x[o], res2[o])))
signs = np.sign(res2[o])
print(f"  sign changes along x: {int(np.sum(signs[1:] != signs[:-1]))} of {len(x) - 1}")
print(f"  residual at smallest x = {res2[o][0] * 1e3:+.2f} mV, at largest x = {res2[o][-1] * 1e3:+.2f} mV")

# ---- C3: three-parameter fit (with offset) ----
fit3 = fit_bar(x, v, d, L, current, area, offset=True)
res3 = v - predict(x, fit3)
residual_plot(res3, "C3: residuals, 3-parameter fit (with offset $v_0$)", "C3_residuals_3param.png")
print("\nC3 (offset=True):", fit3)
print(f"  residual RMS = {rms(res3) * 1e3:.3f} mV  ({rms(res3) / noise_std:.2f} x noise_std)")
print(f"  max |residual| = {np.abs(res3).max() * 1e3:.2f} mV, "
      f"sign changes: {int(np.sum(np.sign(res3[o])[1:] != np.sign(res3[o])[:-1]))} of {len(x) - 1}")
# unbiased estimate of noise using N - p degrees of freedom
print(f"  sqrt(SSR/(N-3)) = {np.sqrt(np.sum(res3 ** 2) / (len(x) - 3)) * 1e3:.3f} mV")

# data + both fitted models
xs = np.linspace(0, L, 400)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(x * 100, v, "o", label="measured $v_i$")
ax.plot(xs * 100, predict(xs, fit2), label="2-param fit (no offset)")
ax.plot(xs * 100, predict(xs, fit3), "--", label="3-param fit (with $v_0$)")
ax.axvline(d * 100, color="tab:red", ls=":", label="interface x = d")
ax.set_xlabel("x [cm]"); ax.set_ylabel("voltage [V]"); ax.legend(fontsize=8)
ax.set_title("Measured voltages and fitted models")
fig.tight_layout(); fig.savefig(FIG / "data_and_fits.png", dpi=150); plt.close(fig)

# ---- C4: scikit-learn with default settings ----
A2 = design_matrix(x, d, L, J, offset=False)
lr = LinearRegression().fit(A2, v)
sk = {"sigma1": 1 / lr.coef_[0], "sigma2": 1 / lr.coef_[1], "intercept": lr.intercept_}
print("\nC4 sklearn LinearRegression():", sk)
print("  fit_intercept =", lr.fit_intercept)
lr_noint = LinearRegression(fit_intercept=False).fit(A2, v)
print("  with fit_intercept=False:", 1 / lr_noint.coef_[0], 1 / lr_noint.coef_[1])

# fields
E1, E2 = J / fit3["sigma1"], J / fit3["sigma2"]
print(f"\nE1 = {E1:.6g} V/m, E2 = {E2:.6g} V/m, E2/E1 = {E2 / E1:.4f}, sigma1/sigma2 = {fit3['sigma1'] / fit3['sigma2']:.4f}")

# ---- D: Monte Carlo, offset fit as truth ----
rng = np.random.default_rng(250972)
v_true = predict(x, fit3)
spread = {}
for k in (1, 2):
    s1 = np.empty(500)
    for i in range(500):
        v_fake = v_true + rng.normal(0.0, k * noise_std, size=x.shape)
        s1[i] = fit_bar(x, v_fake, d, L, current, area, offset=True)["sigma1"]
    spread[k] = float(np.std(s1, ddof=1))
    print(f"\nD: noise = {k} x noise_std: std(sigma1_hat) = {spread[k]:.5g} S/m, "
          f"mean = {s1.mean():.5g} (truth {fit3['sigma1']:.5g})")
ratio = spread[2] / spread[1]
print(f"D: ratio = {ratio:.3f}")
# analytic linear-error-propagation value for comparison
A3 = design_matrix(x, d, L, J, offset=True)
cov_rho1 = noise_std ** 2 * np.linalg.inv(A3.T @ A3)[0, 0]
print(f"D: linearised prediction std(sigma1) ~ {np.sqrt(cov_rho1) * fit3['sigma1'] ** 2:.5g} S/m at 1x noise")

answers = {
    "sigma1_2param": fit2["sigma1"],
    "sigma2_2param": fit2["sigma2"],
    "sigma1": fit3["sigma1"],
    "sigma2": fit3["sigma2"],
    "v0": fit3["v0"],
    "residual_rms_3param": rms(res3),
    "sigma1_sklearn": float(sk["sigma1"]),
    "sigma2_sklearn": float(sk["sigma2"]),
    "E1": float(E1),
    "E2": float(E2),
}
(HERE / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
print("\nanswers.json:", json.dumps(answers, indent=2))
