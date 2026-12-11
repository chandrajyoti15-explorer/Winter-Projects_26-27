import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from week01 import design_matrix, fit_bar

os.makedirs("figures", exist_ok=True)

D = np.load("../../Assignments/Week01/data/250536_KhushiGodara.npz")
x = np.asarray(D["x"], dtype=float)
v = np.asarray(D["v"], dtype=float)
d = float(D["d"])
L = float(D["L"])
area = float(D["area"])
current = float(D["current"])
noise_std = float(D["noise_std"])
J = current / area


def predict_v(x_pos, fit_res):
    A = design_matrix(x_pos, d, L, J, offset=True)
    theta = np.array([1.0 / fit_res["sigma1"], 1.0 / fit_res["sigma2"], fit_res["v0"]], dtype=float)
    return A @ theta


# Part C1 & C2: offset=False
fit_2p = fit_bar(x, v, d, L, current, area, offset=False)
res_2p = v - predict_v(x, fit_2p)
rms_2p = float(np.sqrt(np.mean(res_2p ** 2)))

plt.figure(figsize=(7, 4))
plt.plot(x, res_2p * 1e3, "o", label="Residuals (v - v_hat)")
plt.axhline(0.0, color="gray", linestyle=":", linewidth=1)
plt.axvline(d, color="red", linestyle="--", label=f"Interface x = d ({d:.4g} m)")
plt.xlabel("Probe position x [m]")
plt.ylabel("Residual [mV]")
plt.title("Residuals without offset (offset=False)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/residuals_no_offset.png", dpi=200)
plt.close()

# Part C3: offset=True
fit_3p = fit_bar(x, v, d, L, current, area, offset=True)
res_3p = v - predict_v(x, fit_3p)
rms_3p = float(np.sqrt(np.mean(res_3p ** 2)))

plt.figure(figsize=(7, 4))
plt.plot(x, res_3p * 1e3, "o", label="Residuals (v - v_hat)")
plt.axhline(0.0, color="gray", linestyle=":", linewidth=1)
plt.axvline(d, color="red", linestyle="--", label=f"Interface x = d ({d:.4g} m)")
plt.xlabel("Probe position x [m]")
plt.ylabel("Residual [mV]")
plt.title("Residuals with offset (offset=True)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/residuals_with_offset.png", dpi=200)
plt.close()

# Part C4: sklearn & electric fields
sk = LinearRegression().fit(design_matrix(x, d, L, J, offset=False), v)
E1 = float(J / fit_3p["sigma1"])
E2 = float(J / fit_3p["sigma2"])

answers = {
    "sigma1_2param": fit_2p["sigma1"],
    "sigma2_2param": fit_2p["sigma2"],
    "sigma1": fit_3p["sigma1"],
    "sigma2": fit_3p["sigma2"],
    "v0": fit_3p["v0"],
    "residual_rms_3param": rms_3p,
    "sigma1_sklearn": float(1.0 / sk.coef_[0]),
    "sigma2_sklearn": float(1.0 / sk.coef_[1]),
    "E1": E1,
    "E2": E2,
}
with open("answers.json", "w") as f:
    json.dump(answers, f, indent=2)

# Part D: 500 Monte Carlo trials
rng = np.random.default_rng(42)
v_true = predict_v(x, fit_3p)
sig1_1x = [fit_bar(x, v_true + rng.normal(0.0, noise_std, size=x.shape), d, L, current, area, offset=True)["sigma1"] for _ in range(500)]
sig1_2x = [fit_bar(x, v_true + rng.normal(0.0, 2.0 * noise_std, size=x.shape), d, L, current, area, offset=True)["sigma1"] for _ in range(500)]

print("std_1x:", float(np.std(sig1_1x)), "std_2x:", float(np.std(sig1_2x)))