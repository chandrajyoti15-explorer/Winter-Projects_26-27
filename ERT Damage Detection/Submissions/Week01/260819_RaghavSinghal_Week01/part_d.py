
import numpy as np
from week01 import design_matrix, fit_bar, solve_lstsq ,solve_normal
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

# Reproducible random numbers
rng = np.random.default_rng(42)


# --------------------------------------------------
# 2. FIND THE OFFSET FIT
# --------------------------------------------------

truth = fit_bar(
    x, v, d, L, current, area, offset=True
)

print("========== OFFSET FIT ==========")
print("Sigma 1 =", truth["sigma1"], "S/m")
print("Sigma 2 =", truth["sigma2"], "S/m")
print("v0 =", truth["v0"], "V")


# --------------------------------------------------
# 3. GENERATE THE TRUE VOLTAGES
# --------------------------------------------------

A = design_matrix(x, d, L, J, offset=True)

theta_true = np.array([
    1 / truth["sigma1"],
    1 / truth["sigma2"],
    truth["v0"]
])

# These are the model voltages without noise
v_true = A @ theta_true


# --------------------------------------------------
# 4. FUNCTION TO RUN 500 SIMULATIONS
# --------------------------------------------------

def simulate(noise_level):

    sigma1_estimates = []

    for i in range(500):

        # Generate random Gaussian noise
        noise = rng.normal(
            0,
            noise_level,
            size=len(x)
        )

        # Create a fake dataset
        v_fake = v_true + noise

        # Fit the fake dataset
        result = fit_bar(
            x, v_fake, d, L,
            current, area,
            offset=True
        )

        # Store estimated sigma1
        sigma1_estimates.append(result["sigma1"])

    # Convert list into NumPy array
    sigma1_estimates = np.array(sigma1_estimates)

    # Calculate standard deviation
    spread = np.std(sigma1_estimates)

    return spread, sigma1_estimates


# --------------------------------------------------
# 5. SIMULATE WITH ORIGINAL NOISE
# --------------------------------------------------

spread1, estimates1 = simulate(noise_std)


# --------------------------------------------------
# 6. SIMULATE WITH DOUBLE NOISE
# --------------------------------------------------

spread2, estimates2 = simulate(2 * noise_std)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== PART D RESULTS ==========")

print("Original noise =", noise_std, "V")
print("Doubled noise =", 2 * noise_std, "V")

print("\nSpread with original noise:")
print(spread1, "S/m")

print("\nSpread with doubled noise:")
print(spread2, "S/m")

print("\nRatio of spreads:")
print(spread2 / spread1)

print("\nMean sigma1 with original noise:")
print(np.mean(estimates1), "S/m")

print("\nMean sigma1 with doubled noise:")
print(np.mean(estimates2), "S/m")
