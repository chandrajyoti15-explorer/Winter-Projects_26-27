import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from week01 import design_matrix, fit_bar

# Resolve dataset path both in the repository structure and on Desktop
CANDIDATE_PATHS = [
    BASE_DIR / "../../../Assignments/Week01/data/260405_GeddamRishit.npz",
    BASE_DIR / "../260405_GeddamRishit.npz",
]
DATA_PATH = next((p.resolve() for p in CANDIDATE_PATHS if p.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "Could not find 260405_GeddamRishit.npz in Assignments/Week01/data/ or parent directory."
    )

# --- 1. Load dataset ---
D = np.load(DATA_PATH)
x = D["x"] if "x" in D else D["X"]
v = D["v"] if "v" in D else D["V"]
d = float(D["d"])
L = float(D["L"])
area = float(D["area"])
current = float(D["current"])
noise_std = float(D["noise_std"])
J = current / area

print(f"Loaded {len(x)} probes from {DATA_PATH.name}")
print(f"d = {d:.4f} m, L = {L:.4f} m, J = {J:.4f} A/m^2, noise_std = {noise_std * 1e3:.4f} mV")

# --- 2. Part C1 & C2: 2-parameter fit (offset=False) ---
res_2p = fit_bar(x, v, d, L, current, area, offset=False)
A_2p = design_matrix(x, d, L, J, offset=False)
theta_2p = np.array([1.0 / res_2p["sigma1"], 1.0 / res_2p["sigma2"]])
v_hat_2p = A_2p @ theta_2p
resid_2p = v - v_hat_2p
rms_2p = float(np.sqrt(np.mean(resid_2p**2)))

print("\n--- C1/C2: 2-Parameter Fit (offset=False) ---")
print(f"sigma1_2param = {res_2p['sigma1']:.6f} S/m")
print(f"sigma2_2param = {res_2p['sigma2']:.6f} S/m")
print(f"Residual RMS  = {rms_2p * 1e3:.4f} mV (vs noise_std = {noise_std * 1e3:.4f} mV)")
print(f"Residual range: {resid_2p.min() * 1e3:.4f} mV to {resid_2p.max() * 1e3:.4f} mV")

# --- 3. Part C3: 3-parameter fit (offset=True) ---
res_3p = fit_bar(x, v, d, L, current, area, offset=True)
A_3p = design_matrix(x, d, L, J, offset=True)
theta_3p = np.array([1.0 / res_3p["sigma1"], 1.0 / res_3p["sigma2"], res_3p["v0"]])
v_hat_3p = A_3p @ theta_3p
resid_3p = v - v_hat_3p
rms_3p = float(np.sqrt(np.mean(resid_3p**2)))

E1 = float(J / res_3p["sigma1"])
E2 = float(J / res_3p["sigma2"])

print("\n--- C3: 3-Parameter Fit (offset=True) ---")
print(f"sigma1       = {res_3p['sigma1']:.6f} S/m")
print(f"sigma2       = {res_3p['sigma2']:.6f} S/m")
print(f"v0           = {res_3p['v0'] * 1e3:.4f} mV ({res_3p['v0']:.6f} V)")
print(f"Residual RMS = {rms_3p * 1e3:.4f} mV (vs noise_std = {noise_std * 1e3:.4f} mV)")
print(f"Residual range: {resid_3p.min() * 1e3:.4f} mV to {resid_3p.max() * 1e3:.4f} mV")
print(f"E1 = {E1:.6f} V/m, E2 = {E2:.6f} V/m")

# --- 4. Part C4: scikit-learn LinearRegression check ---
reg = LinearRegression().fit(A_2p, v)
sigma1_sk = float(1.0 / reg.coef_[0])
sigma2_sk = float(1.0 / reg.coef_[1])

print("\n--- C4: scikit-learn LinearRegression (default settings) ---")
print(f"sigma1_sklearn = {sigma1_sk:.6f} S/m")
print(f"sigma2_sklearn = {sigma2_sk:.6f} S/m")
print(f"intercept      = {reg.intercept_:.6f} V")

# --- 5. Save Residual Plots ---
fig_dir = BASE_DIR / "figures"
fig_dir.mkdir(exist_ok=True)

plt.figure(figsize=(7, 4))
plt.axhline(0, color="black", lw=1, ls="--")
plt.axvline(d, color="red", lw=1.2, ls=":", label=f"Interface x = d ({d:.3f} m)")
plt.scatter(x, resid_2p * 1e3, color="tab:blue", label="Residuals (v - v_hat)")
plt.xlabel("Position x [m]")
plt.ylabel("Residual [mV]")
plt.title("2-Parameter Fit Residuals (offset=False)")
plt.legend()
plt.tight_layout()
plt.savefig(fig_dir / "residuals_2param.png", dpi=200)
plt.close()

plt.figure(figsize=(7, 4))
plt.axhline(0, color="black", lw=1, ls="--")
plt.axvline(d, color="red", lw=1.2, ls=":", label=f"Interface x = d ({d:.3f} m)")
plt.scatter(x, resid_3p * 1e3, color="tab:green", label="Residuals (v - v_hat)")
plt.xlabel("Position x [m]")
plt.ylabel("Residual [mV]")
plt.title("3-Parameter Fit Residuals (offset=True)")
plt.legend()
plt.tight_layout()
plt.savefig(fig_dir / "residuals_3param.png", dpi=200)
plt.close()

# --- 6. Write answers.json ---
answers = {
    "sigma1_2param": res_2p["sigma1"],
    "sigma2_2param": res_2p["sigma2"],
    "sigma1": res_3p["sigma1"],
    "sigma2": res_3p["sigma2"],
    "v0": res_3p["v0"],
    "residual_rms_3param": rms_3p,
    "sigma1_sklearn": sigma1_sk,
    "sigma2_sklearn": sigma2_sk,
    "E1": E1,
    "E2": E2,
}
with open(BASE_DIR / "answers.json", "w") as f:
    json.dump(answers, f, indent=2)
print("\nWrote answers.json and saved plots in figures/")

# --- 7. Part D: Monte Carlo Check (commit predictions.md BEFORE committing this script!) ---
rng = np.random.default_rng(42)
v_true = v_hat_3p


def mc_sigma1_std(noise_level, trials=500):
    s1_estimates = np.empty(trials)
    for i in range(trials):
        v_noisy = v_true + rng.normal(0.0, noise_level, size=len(x))
        s1_estimates[i] = fit_bar(x, v_noisy, d, L, current, area, offset=True)["sigma1"]
    return float(np.std(s1_estimates, ddof=1))


sd_1x = mc_sigma1_std(noise_std)
sd_2x = mc_sigma1_std(2.0 * noise_std)

print("\n--- Part D: Monte Carlo Spread of sigma1 (500 trials) ---")
print(f"SD(sigma1) at 1x noise_std = {sd_1x:.6f} S/m")
print(f"SD(sigma1) at 2x noise_std = {sd_2x:.6f} S/m")
print(f"Empirical ratio (2x / 1x)  = {sd_2x / sd_1x:.4f}")