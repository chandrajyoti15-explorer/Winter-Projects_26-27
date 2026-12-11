
import os
import numpy as np
import matplotlib.pyplot as plt

from week01 import fit_bar, design_matrix


# --------------------------------------------------
# 1. Load your personal dataset
# --------------------------------------------------

data = np.load("250333_DevashishDev.npz")

x = data["x"]
v = data["v"]

d = float(data["d"])
L = float(data["L"])
current = float(data["current"])
area = float(data["area"])
noise_std = float(data["noise_std"])

J = current / area


# --------------------------------------------------
# 2. Fit the original data with voltage offset
# --------------------------------------------------

true_fit = fit_bar(
    x, v, d, L, current, area,
    offset=True
)

print("Three-parameter fit used as simulation truth:")
print(true_fit)


# --------------------------------------------------
# 3. Construct the true voltage model
# --------------------------------------------------

A = design_matrix(x, d, L, J, offset=True)

# The unknown parameter vector is:
# [rho1, rho2, v0]

theta_true = np.array([
    1 / true_fit["sigma1"],
    1 / true_fit["sigma2"],
    true_fit["v0"]
])

# Predicted voltages without measurement noise
v_true = A @ theta_true


# --------------------------------------------------
# 4. Simulate 500 datasets for each noise level
# --------------------------------------------------

rng = np.random.default_rng(42)

n_simulations = 500

sigma1_original = []
sigma1_doubled = []

for i in range(n_simulations):

    # Case 1: Original measurement noise
    noise_1 = rng.normal(
        loc=0,
        scale=noise_std,
        size=len(x)
    )

    v_fake_1 = v_true + noise_1

    result_1 = fit_bar(
        x, v_fake_1, d, L, current, area,
        offset=True
    )

    sigma1_original.append(result_1["sigma1"])


    # Case 2: Doubled measurement noise
    noise_2 = rng.normal(
        loc=0,
        scale=2 * noise_std,
        size=len(x)
    )

    v_fake_2 = v_true + noise_2

    result_2 = fit_bar(
        x, v_fake_2, d, L, current, area,
        offset=True
    )

    sigma1_doubled.append(result_2["sigma1"])


# Convert lists to NumPy arrays
sigma1_original = np.array(sigma1_original)
sigma1_doubled = np.array(sigma1_doubled)


# --------------------------------------------------
# 5. Calculate spread of conductivity estimates
# --------------------------------------------------

std_original = np.std(sigma1_original)
std_doubled = np.std(sigma1_doubled)

mean_original = np.mean(sigma1_original)
mean_doubled = np.mean(sigma1_doubled)

ratio = std_doubled / std_original

print("\n---------------- PART D RESULTS ----------------")

print("Number of simulations:", n_simulations)

print("\nOriginal noise:")
print("Noise standard deviation:", noise_std, "V")
print("Mean sigma1:", mean_original, "S/m")
print("Standard deviation:", std_original, "S/m")

print("\nDoubled noise:")
print("Noise standard deviation:", 2 * noise_std, "V")
print("Mean sigma1:", mean_doubled, "S/m")
print("Standard deviation:", std_doubled, "S/m")

print("\nRatio of spreads:")
print("Doubled / Original =", ratio)


# --------------------------------------------------
# 6. Plot the distributions
# --------------------------------------------------

os.makedirs("figures", exist_ok=True)

plt.figure(figsize=(9, 5))

plt.hist(
    sigma1_original,
    bins=25,
    alpha=0.6,
    label="Original noise (5 mV)"
)

plt.hist(
    sigma1_doubled,
    bins=25,
    alpha=0.6,
    label="Doubled noise (10 mV)"
)

plt.axvline(
    true_fit["sigma1"],
    linestyle="--",
    label="True fitted sigma1"
)

plt.xlabel("Estimated conductivity sigma1 (S/m)")
plt.ylabel("Frequency")
plt.title("Spread of sigma1 estimates under different noise levels")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "figures/partD_sigma1_spread.png",
    dpi=300
)

plt.show()

print("\nPlot saved to figures/partD_sigma1_spread.png")
