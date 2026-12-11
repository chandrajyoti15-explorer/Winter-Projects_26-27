import numpy as np
import matplotlib.pyplot as plt
from week01 import design_matrix, fit_bar
from sklearn.linear_model import LinearRegression
from pathlib import Path
STUDENT_ID = "250220_AryanTrivedi"

base = Path(__file__).resolve().parent

data_path = (
    base.parents[2]
    / "Assignments"
    / "Week01"
    / "data"
    / f"{STUDENT_ID}.npz"
)

if not data_path.exists():
    raise FileNotFoundError(f"Dataset not found: {data_path}")

D = np.load(data_path)

x = D["x"]
v = D["v"]
d = D["d"]
L = D["L"]
area = D["area"]
current = D["current"]
noise_std = D["noise_std"]

J = current / area


figures = base / "figures"
figures.mkdir(exist_ok=True)


# C1: Fit without offset

fit2 = fit_bar(x, v, d, L, current, area, offset=False)

sigma1_2 = fit2["sigma1"]
sigma2_2 = fit2["sigma2"]

print("\nC1: Fit without offset")
print("Sigma1 (S/m):", sigma1_2)
print("Sigma2 (S/m):", sigma2_2)

A2 = design_matrix(x, d, L, J, offset=False)

theta2 = np.array([1/sigma1_2, 1/sigma2_2])

v_pred2 = A2 @ theta2

residuals2 = v - v_pred2


plt.figure(figsize=(8, 5))
plt.scatter(x, residuals2 * 1000)

plt.axvline(d, color="red", linestyle="--", label="Interface")
plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Position x (m)")
plt.ylabel("Residuals (mV)")
plt.title("Residuals without offset")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(figures / "residuals_2param.png", dpi=300)
plt.close()
# C2: Residual analysis

rms2 = np.sqrt(np.mean(residuals2**2))

print("\nC2: Residual analysis")
print("Minimum residual (mV):", np.min(residuals2)*1000)
print("Maximum residual (mV):", np.max(residuals2)*1000)
print("Residual RMS (mV):", rms2*1000)
print("Noise standard deviation (mV):", noise_std*1000)
print("RMS/Noise ratio:", rms2/noise_std)


# C3: Fit with offset

fit3 = fit_bar(x, v, d, L, current, area, offset=True)

sigma1_3 = fit3["sigma1"]
sigma2_3 = fit3["sigma2"]
v0 = fit3["v0"]

A3 = design_matrix(x, d, L, J, offset=True)

theta3 = np.array([1/sigma1_3, 1/sigma2_3, v0])

v_pred3 = A3 @ theta3

residuals3 = v - v_pred3

rms3 = np.sqrt(np.mean(residuals3**2))

print("\nC3: Fit with offset")
print("Sigma1 (S/m):", sigma1_3)
print("Sigma2 (S/m):", sigma2_3)
print("Voltage offset (V):", v0)
print("Residual RMS (mV):", rms3*1000)
print("Noise standard deviation (mV):", noise_std*1000)
print("RMS/Noise ratio:", rms3/noise_std)


plt.figure(figsize=(8, 5))
plt.scatter(x, residuals3 * 1000)

plt.axvline(d, color="red", linestyle="--", label="Interface")
plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Position x (m)")
plt.ylabel("Residuals (mV)")
plt.title("Residuals with offset")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(figures / "residuals_3param.png", dpi=300)
plt.close()


# C4: Scikit-learn comparison

model = LinearRegression()

model.fit(A2, v)

sigma1_sk = 1/model.coef_[0]
sigma2_sk = 1/model.coef_[1]
v0_sk = model.intercept_

print("\nC4: Scikit-learn comparison")
print("Sigma1 (S/m):", sigma1_sk)
print("Sigma2 (S/m):", sigma2_sk)
print("Voltage offset (V):", v0_sk)
print("Fit intercept:", model.fit_intercept)

# Electric field calculation using the offset fit

E1 = J / sigma1_3
E2 = J / sigma2_3

print("\nElectric field")
print("E1 (V/m):", E1)
print("E2 (V/m):", E2)

# Part D: Predict, then check

np.random.seed(42)

sigma1_original_noise = []
sigma1_double_noise = []

# Simulation with original noise

for i in range(500):

    noise = np.random.normal(0, noise_std, size=len(x))

    v_fake = v_pred3 + noise

    result = fit_bar(x, v_fake, d, L, current, area, offset=True)

    sigma1_original_noise.append(result["sigma1"])

# Simulation with double noise

for i in range(500):

    noise = np.random.normal(0, 2*noise_std, size=len(x))

    v_fake = v_pred3 + noise

    result = fit_bar(x, v_fake, d, L, current, area, offset=True)

    sigma1_double_noise.append(result["sigma1"])


# Calculating the spread of conductivity estimates

std1 = np.std(sigma1_original_noise)
std2 = np.std(sigma1_double_noise)

ratio = std2 / std1

print("\nPart D:Simulation")
print("Spread with original noise (S/m):", std1)
print("Spread with double noise (S/m):", std2)
print("Ratio:", ratio)

D.close()
