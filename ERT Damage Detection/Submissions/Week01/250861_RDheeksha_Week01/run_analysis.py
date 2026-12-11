"""Reproduce Week 1 fit, residual plots, answers and Part D simulation."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, fit_bar, solve_lstsq

DATA = Path("250861_RDheeksha.npz")  # keep the data file beside this script
OUT = Path(".")
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

D = np.load(DATA)
x, v = D["x"], D["v"]
d, L = float(D["d"]), float(D["L"])
area, current = float(D["area"]), float(D["current"])
noise_std = float(D["noise_std"])
J = current / area

A2 = design_matrix(x, d, L, J, offset=False)
A3 = design_matrix(x, d, L, J, offset=True)
theta2 = solve_lstsq(A2, v)
theta3 = solve_lstsq(A3, v)
res2, res3 = v - A2 @ theta2, v - A3 @ theta3
rms2 = float(np.sqrt(np.mean(res2**2)))
rms3 = float(np.sqrt(np.mean(res3**2)))
fit2 = fit_bar(x, v, d, L, current, area, offset=False)
fit3 = fit_bar(x, v, d, L, current, area, offset=True)
E1, E2 = J / fit3["sigma1"], J / fit3["sigma2"]

# Default LinearRegression includes an intercept.
sk = LinearRegression().fit(A2, v)
print("sklearn intercept:", sk.intercept_)
print("sklearn coefficients:", sk.coef_)

for name, residuals in (("residuals_offset_false", res2),
                        ("residuals_offset_true", res3)):
    plt.figure(figsize=(8, 4.6))
    plt.axhline(0, linewidth=1)
    plt.axvline(d, linestyle="--", label=f"d = {d:.4f} m")
    plt.scatter(x, residuals * 1000)
    plt.xlabel("Probe position x (m)")
    plt.ylabel("Residual (mV)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=180)
    plt.close()

rng = np.random.default_rng(42)
truth = A3 @ theta3
spreads = []
simulations = []
for sd in (noise_std, 2 * noise_std):
    estimates = []
    for _ in range(500):
        fake_v = truth + rng.normal(0, sd, size=x.size)
        theta = np.linalg.lstsq(A3, fake_v, rcond=None)[0]
        estimates.append(1 / theta[0])
    estimates = np.asarray(estimates)
    simulations.append(estimates)
    spreads.append(float(np.std(estimates)))

plt.figure(figsize=(8, 4.6))
plt.hist(simulations[0], bins=25, alpha=0.65, label=f"noise={noise_std:.3f} V")
plt.hist(simulations[1], bins=25, alpha=0.55, label=f"noise={2*noise_std:.3f} V")
plt.xlabel("Estimated conductivity sigma1 (S/m)")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "part_d_sigma1_spread.png", dpi=180)
plt.close()

answers = {
    "sigma1": fit3["sigma1"], "sigma2": fit3["sigma2"],
    "v0": fit3["v0"], "residual_rms_3param": rms3,
    "E1": E1, "E2": E2,
    "sigma1_2param": fit2["sigma1"], "sigma2_2param": fit2["sigma2"],
}
(OUT / "answers.json").write_text(json.dumps(answers, indent=2) + "\\n")
print("2-parameter fit:", fit2, "RMS:", rms2)
print("offset fit:", fit3, "RMS:", rms3, "E1:", E1, "E2:", E2)
print("Part D spreads:", spreads, "ratio:", spreads[1] / spreads[0])
