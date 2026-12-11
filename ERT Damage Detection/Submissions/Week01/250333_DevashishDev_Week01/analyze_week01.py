
import numpy as np
import matplotlib.pyplot as plt
from week01 import fit_bar, design_matrix
from sklearn.linear_model import LinearRegression

# -----------------------------------------
# 1. Load individual dataset
# -----------------------------------------

data = np.load("250333_DevashishDev.npz")

x = data["x"]
v = data["v"]
d = float(data["d"])
L = float(data["L"])
current = float(data["current"])
area = float(data["area"])
noise_std = float(data["noise_std"])

J = current / area

# -----------------------------------------
# 2. Fit both models
# -----------------------------------------

result_2 = fit_bar(
    x, v, d, L, current, area,
    offset=False
)

result_3 = fit_bar(
    x, v, d, L, current, area,
    offset=True
)

print("Two-parameter fit:")
print(result_2)

print("\nThree-parameter fit:")
print(result_3)

# -----------------------------------------
# 3. Calculate residuals
# -----------------------------------------

results = {}

for offset, result in [(False, result_2), (True, result_3)]:

    A = design_matrix(x, d, L, J, offset)

    theta = [
        1 / result["sigma1"],
        1 / result["sigma2"]
    ]

    if offset:
        theta.append(result["v0"])

    theta = np.array(theta)

    predicted = A @ theta
    residuals = v - predicted

    rms = np.sqrt(np.mean(residuals**2))

    results[offset] = {
        "predicted": predicted,
        "residuals": residuals,
        "rms": rms
    }

    print("\nOffset:", offset)
    print("Residual RMS:", rms, "V")
    print("Residual RMS:", rms * 1000, "mV")
    print("Measurement noise:", noise_std, "V")

# -----------------------------------------
# 4. Plot residuals
# -----------------------------------------

for offset in [False, True]:

    residuals = results[offset]["residuals"] * 1000

    plt.figure(figsize=(9, 5))

    plt.scatter(x, residuals, label="Residuals")

    plt.axhline(
        0, linestyle="--", label="Zero residual"
    )

    plt.axhline(
        noise_std * 1000,
        linestyle=":", label="+ Measurement noise"
    )

    plt.axhline(
        -noise_std * 1000,
        linestyle=":", label="- Measurement noise"
    )

    plt.axvline(
        d, linestyle="--", label="Interface (x = d)"
    )

    if offset:
        title = "Residuals: Three-parameter fit"
        filename = "residuals_3param.png"
    else:
        title = "Residuals: Two-parameter fit"
        filename = "residuals_2param.png"

    plt.xlabel("Probe position x (m)")
    plt.ylabel("Residual (mV)")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()

# -----------------------------------------
# 5. C4: Scikit-learn comparison
# -----------------------------------------

A_2 = design_matrix(x, d, L, J, offset=False)

# Default settings: fit_intercept=True
model_default = LinearRegression()
model_default.fit(A_2, v)

rho1_default, rho2_default = model_default.coef_

sigma1_default = 1 / rho1_default
sigma2_default = 1 / rho2_default
v0_default = model_default.intercept_

print("\nScikit-learn (default settings):")
print("sigma1:", sigma1_default)
print("sigma2:", sigma2_default)
print("intercept:", v0_default)

# fit_intercept=False
model_no_intercept = LinearRegression(
    fit_intercept=False
)

model_no_intercept.fit(A_2, v)

sigma1_no = 1 / model_no_intercept.coef_[0]
sigma2_no = 1 / model_no_intercept.coef_[1]

print("\nScikit-learn (fit_intercept=False):")
print("sigma1:", sigma1_no)
print("sigma2:", sigma2_no)
