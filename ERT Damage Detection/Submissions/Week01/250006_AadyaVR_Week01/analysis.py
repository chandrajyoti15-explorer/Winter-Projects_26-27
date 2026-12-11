
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
import numpy as np
import matplotlib.pyplot as plt

from week01 import design_matrix, fit_bar

# Load your personal dataset
D = np.load(os.path.join(BASE_DIR, "250006_AadyaR.npz"))

x = D["x"]
v = D["v"]

d = float(D["d"])
L = float(D["L"])
area = float(D["area"])
current = float(D["current"])
noise_std = float(D["noise_std"])

J = current / area

print("Current density:", J)
print("Noise standard deviation:", noise_std)



# Fit without voltage offset
result_2 = fit_bar(
    x, v, d, L, current, area,
    offset=False
)

print("\nTwo-parameter fit")
print(result_2)

# Construct the two-column matrix
A2 = design_matrix(x, d, L, J, offset=False)

# Predicted voltages
v_pred_2 = A2 @ np.linalg.lstsq(
    A2, v, rcond=None
)[0]

# Residuals
residuals_2 = v - v_pred_2

print("Residual RMS:",
      np.sqrt(np.mean(residuals_2**2)))



plt.figure(figsize=(9, 5))

plt.scatter(x, residuals_2 * 1000)

plt.axhline(0, color="black", linestyle="--")
plt.axvline(d, color="red", linestyle="--",
            label="Interface x = d")

plt.xlabel("Probe position x (m)")
plt.ylabel("Residual (mV)")
plt.title("Residuals: Two-Parameter Fit")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(FIGURES_DIR, "residuals_2param.png"),
            dpi=300, bbox_inches="tight")

plt.show()


# ==========================================
# PART C3: THREE-PARAMETER FIT
# ==========================================

result_3 = fit_bar(
    x, v, d, L, current, area,
    offset=True
)

print("\nThree-parameter fit")
print(result_3)

# Create three-column design matrix
A3 = design_matrix(x, d, L, J, offset=True)

# Solve for resistivities and voltage offset
theta3 = np.linalg.lstsq(A3, v, rcond=None)[0]

# Predicted voltages
v_pred_3 = A3 @ theta3

# Residuals
residuals_3 = v - v_pred_3

# RMS
rms_3 = np.sqrt(np.mean(residuals_3**2))

print("Residual RMS:", rms_3)

# Plot
plt.figure(figsize=(9, 5))
plt.scatter(x, residuals_3 * 1000)

plt.axhline(0, color="black", linestyle="--")
plt.axvline(d, color="red", linestyle="--",
            label="Interface x = d")

plt.xlabel("Probe position x (m)")
plt.ylabel("Residual (mV)")
plt.title("Residuals: Three-Parameter Fit")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(FIGURES_DIR, "residuals_3param.png"),
            dpi=300, bbox_inches="tight")

plt.show()

E1 = J / result_3["sigma1"]
E2 = J / result_3["sigma2"]

print("E1:", E1)
print("E2:", E2)


# ==========================================
# PART C4: SCIKIT-LEARN COMPARISON
# ==========================================

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(A2, v)

sigma1_sklearn = 1 / model.coef_[0]
sigma2_sklearn = 1 / model.coef_[1]

print("\nScikit-learn results")
print("Sigma1:", sigma1_sklearn)
print("Sigma2:", sigma2_sklearn)
print("Intercept:", model.intercept_)


# Part D: Monte Carlo simulation
rng = np.random.default_rng(42)

n_simulations = 500
sigma1_spread = []

for noise_level in [noise_std, 2 * noise_std]:
    estimates = []

    for _ in range(n_simulations):
        noisy_v = v + rng.normal(0, noise_level, size=v.shape)

        result = fit_bar(
            x, noisy_v, d, L, current, area, offset=True
        )

        estimates.append(result["sigma1"])

    spread = np.std(estimates, ddof=1)
    sigma1_spread.append(spread)

    print(
        f"Noise std = {noise_level:.6f} V: "
        f"sigma1 spread = {spread:.6f} S/m"
    )
