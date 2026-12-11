
import numpy as np
import matplotlib.pyplot as plt
import os

from week01 import design_matrix, fit_bar
from sklearn.linear_model import LinearRegression

from io import BytesIO
import urllib.request

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------
url = "https://raw.githubusercontent.com/electricalengineersiitk/Winter-Projects_26-27/main/ERT%20Damage%20Detection/Assignments/Week01/data/260819_RaghavSinghal.npz"
with urllib.request.urlopen(url) as response:
    data = response.read()
D = np.load(BytesIO(data))

x = D["x"]
v = D["v"]
d = float(D["d"])
L = float(D["L"])
area = float(D["area"])
current = float(D["current"])
noise_std = float(D["noise_std"])

J = current / area

# Create folder for graphs
os.makedirs("figures", exist_ok=True)

print("Current density J =", J, "A/m^2")
print("Noise standard deviation =", noise_std * 1000, "mV")


# --------------------------------------------------
# C1. FIT WITHOUT OFFSET
# --------------------------------------------------

result1 = fit_bar(
    x, v, d, L, current, area, offset=False
)

sigma1_2param = result1["sigma1"]
sigma2_2param = result1["sigma2"]

# Construct the design matrix without offset
A1 = design_matrix(x, d, L, J, offset=False)

# Convert conductivity back into resistivity
rho1 = 1 / sigma1_2param
rho2 = 1 / sigma2_2param

# Predicted voltage
theta1 = np.array([rho1, rho2])
v_pred1 = A1 @ theta1

# Residuals = measured voltage - predicted voltage
residual1 = v - v_pred1

print("\n========== C1: WITHOUT OFFSET ==========")
print("Sigma 1 =", sigma1_2param, "S/m")
print("Sigma 2 =", sigma2_2param, "S/m")

# Plot residuals in mV
plt.figure(figsize=(8, 5))
plt.scatter(x, residual1 * 1000)
plt.axhline(0, linestyle="--", color="black")
plt.axvline(d, linestyle=":", color="red", label="Layer boundary")
plt.xlabel("Probe position x (m)")
plt.ylabel("Residual (mV)")
plt.title("C1: Residuals without offset")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/part_c1_residuals.png", dpi=160)
plt.show()


# --------------------------------------------------
# C2. EXAMINE THE RESIDUALS
# --------------------------------------------------

rms1 = np.sqrt(np.mean(residual1 ** 2))

print("\n========== C2: RESIDUAL ANALYSIS ==========")
print("Minimum residual =", np.min(residual1) * 1000, "mV")
print("Maximum residual =", np.max(residual1) * 1000, "mV")
print("Residual RMS =", rms1 * 1000, "mV")
print("Noise standard deviation =", noise_std * 1000, "mV")


# --------------------------------------------------
# C3. FIT WITH OFFSET
# --------------------------------------------------

result2 = fit_bar(
    x, v, d, L, current, area, offset=True
)

sigma1_offset = result2["sigma1"]
sigma2_offset = result2["sigma2"]
v0 = result2["v0"]

# Construct design matrix with offset
A2 = design_matrix(x, d, L, J, offset=True)

# Resistivities and offset
theta2 = np.array([
    1 / sigma1_offset,
    1 / sigma2_offset,
    v0
])

# Predicted voltage
v_pred2 = A2 @ theta2

# Residuals
residual2 = v - v_pred2

# Residual RMS
rms2 = np.sqrt(np.mean(residual2 ** 2))

print("\n========== C3: WITH OFFSET ==========")
print("Sigma 1 =", sigma1_offset, "S/m")
print("Sigma 2 =", sigma2_offset, "S/m")
print("v0 =", v0, "V")
print("Residual RMS =", rms2 * 1000, "mV")
print("Noise standard deviation =", noise_std * 1000, "mV")

# Plot residuals in mV
plt.figure(figsize=(8, 5))
plt.scatter(x, residual2 * 1000)
plt.axhline(0, linestyle="--", color="black")
plt.axvline(d, linestyle=":", color="red", label="Layer boundary")
plt.xlabel("Probe position x (m)")
plt.ylabel("Residual (mV)")
plt.title("C3: Residuals with offset")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/part_c3_residuals.png", dpi=160)
plt.show()


# --------------------------------------------------
# C4. SCIKIT-LEARN LINEAR REGRESSION
# --------------------------------------------------

# IMPORTANT: Use design matrix WITHOUT offset here
A3 = design_matrix(x, d, L, J, offset=False)

# Default LinearRegression has fit_intercept=True
model = LinearRegression()
model.fit(A3, v)

# Predictions from sklearn
v_sklearn = model.predict(A3)

print("\n========== C4: SCIKIT-LEARN ==========")
print("Coefficients =", model.coef_)
print("Intercept =", model.intercept_)

# Compare sklearn predictions with our offset fit
difference = np.max(np.abs(v_sklearn - v_pred2))

print("Maximum prediction difference from offset fit =", difference, "V")

print("\nSklearn agrees with the fit WITH OFFSET.")


# --------------------------------------------------
# E1 AND E2 (REQUESTED AT THE END OF PART C)
# --------------------------------------------------

E1 = J / sigma1_offset
E2 = J / sigma2_offset

print("\n========== E1 AND E2 ==========")
print("E1 =", E1, "V/m")
print("E2 =", E2, "V/m")
