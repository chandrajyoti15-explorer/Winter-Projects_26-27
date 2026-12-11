from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, fit_bar, solve_lstsq

here = Path(__file__).resolve().parent
repo_root = here.parents[2] if (
    here.parents[2] / "Assignments").exists() else here.parents[3]
npz_path = repo_root / "Assignments" / \
    "Week01" / "data" / "250279_DharmiBhimani.npz"

data = np.load(npz_path)
x = data["x"]
v = data["v"]
d = float(data["d"])
L = float(data["L"])
area = float(data["area"])
current = float(data["current"])
noise_std = float(data["noise_std"])
J = current / area

# 1. Fit without offset (2-param)
fit_no_off = fit_bar(x, v, d, L, current, area, offset=False)
A0 = design_matrix(x, d, L, J, offset=False)
th0 = solve_lstsq(A0, v)
res0_mv = (v - A0 @ th0) * 1000.0
rms0 = float(np.sqrt(np.mean((v - A0 @ th0) ** 2)))

# 2. Fit with offset (3-param)
fit_off = fit_bar(x, v, d, L, current, area, offset=True)
A1 = design_matrix(x, d, L, J, offset=True)
th1 = solve_lstsq(A1, v)
res1_mv = (v - A1 @ th1) * 1000.0
rms1 = float(np.sqrt(np.mean((v - A1 @ th1) ** 2)))

E1 = J / fit_off["sigma1"]
E2 = J / fit_off["sigma2"]

# 3. scikit-learn LinearRegression default on design_matrix(..., offset=False)
sk_model = LinearRegression().fit(A0, v)

print("No offset:", fit_no_off, "RMS (V):", rms0,
      "min/max res (mV):", res0_mv.min(), res0_mv.max())
print("With offset:", fit_off, "RMS (V):", rms1,
      "min/max res (mV):", res1_mv.min(), res1_mv.max())
print("J:", J, "E1:", E1, "E2:", E2, "noise_std (V):", noise_std)
print("sklearn intercept_:", sk_model.intercept_, "coef_:", sk_model.coef_)
import matplotlib.pyplot as plt

fig_dir = here / "figures"
fig_dir.mkdir(exist_ok=True)

# Plot 1: Residuals without offset (C1)
plt.figure(figsize=(7, 4))
plt.scatter(x, res0_mv)
plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(d, color="red", linestyle="--", label=f"d = {d} m")
plt.xlabel("Position x [m]")
plt.ylabel("Residual v - v_hat [mV]")
plt.title("Residuals vs Position (offset=False)")
plt.legend()
plt.tight_layout()
plt.savefig(fig_dir / "residuals_no_offset.png", dpi=150)
plt.close()

# Plot 2: Residuals with offset (C3)
plt.figure(figsize=(7, 4))
plt.scatter(x, res1_mv)
plt.axhline(0, color="black", linewidth=0.8)
plt.axvline(d, color="red", linestyle="--", label=f"d = {d} m")
plt.xlabel("Position x [m]")
plt.ylabel("Residual v - v_hat [mV]")
plt.title("Residuals vs Position (offset=True)")
plt.legend()
plt.tight_layout()
plt.savefig(fig_dir / "residuals_with_offset.png", dpi=150)
plt.close()
def run_mc_sigma1(
    x, d, L, current, area, sigma1_true, sigma2_true, v0_true, noise_std, n_trials=500, seed=42
):
    rng = np.random.default_rng(seed)
    J = current / area
    A_true = design_matrix(x, d, L, J, offset=True)
    theta_true = np.array([1.0 / sigma1_true, 1.0 / sigma2_true, v0_true], dtype=float)
    v_clean = A_true @ theta_true

    sigma1_ests = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        v_noisy = v_clean + rng.normal(loc=0.0, scale=noise_std, size=len(x))
        est = fit_bar(x, v_noisy, d, L, current, area, offset=True)
        sigma1_ests[i] = est["sigma1"]

    return sigma1_ests


s1_base = run_mc_sigma1(
    x, d, L, current, area,
    fit_off["sigma1"], fit_off["sigma2"], fit_off["v0"],
    noise_std=noise_std, n_trials=500, seed=42
)
s1_double = run_mc_sigma1(
    x, d, L, current, area,
    fit_off["sigma1"], fit_off["sigma2"], fit_off["v0"],
    noise_std=2.0 * noise_std, n_trials=500, seed=43
)

std_base = float(np.std(s1_base, ddof=1))
std_double = float(np.std(s1_double, ddof=1))

print(f"500 trials @ noise_std={noise_std}: mean={np.mean(s1_base):.6f}, std={std_base:.6f}")
print(f"500 trials @ 2*noise_std={2*noise_std}: mean={np.mean(s1_double):.6f}, std={std_double:.6f}")
print(f"Ratio std(2x) / std(1x): {std_double / std_base:.4f}")