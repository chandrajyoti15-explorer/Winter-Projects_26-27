
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, fit_bar

D = np.load(sys.argv[1])
x, v = D["x"].astype(float), D["v"].astype(float)
d, L = float(D["d"]), float(D["L"])
area, current, noise = float(D["area"]), float(D["current"]), float(D["noise_std"])
J = current / area
os.makedirs("figures", exist_ok=True)


def residuals(offset):
    r = fit_bar(x, v, d, L, current, area, offset=offset)
    A = design_matrix(x, d, L, J, offset=offset)
    theta = np.array([1 / r["sigma1"], 1 / r["sigma2"]] + ([r["v0"]] if offset else []))
    return r, v - A @ theta


def plot(res, name, title):
    o = np.argsort(x)
    plt.figure(figsize=(6, 3.5))
    plt.plot(x[o], res[o] * 1e3, "o-")
    plt.axhline(0, color="gray", lw=0.8)
    plt.axvline(d, color="r", ls="--", label="x = d")
    plt.xlabel("x [m]"); plt.ylabel("residual [mV]"); plt.title(title); plt.legend()
    plt.tight_layout(); plt.savefig(f"figures/{name}.png", dpi=150); plt.close()


rms = lambda r: float(np.sqrt(np.mean(r ** 2)))

# C1 / C2
r0, res0 = residuals(False)
plot(res0, "residuals_no_offset", "Residuals, offset=False")
print("C1 offset=False:", r0)
print(f"   residual RMS = {rms(res0)*1e3:.4f} mV, max|res| = {np.abs(res0).max()*1e3:.4f} mV,"
      f" noise_std = {noise*1e3:.4f} mV, RMS/noise = {rms(res0)/noise:.2f}")
o = np.argsort(x)
print("   residual mean (mV) for x<d:", res0[x < d].mean() * 1e3, " x>d:", res0[x > d].mean() * 1e3)

# C3
r1, res1 = residuals(True)
plot(res1, "residuals_offset", "Residuals, offset=True")
print("C3 offset=True:", r1)
print(f"   residual RMS = {rms(res1)*1e3:.4f} mV, noise_std = {noise*1e3:.4f} mV, RMS/noise = {rms(res1)/noise:.2f}")
E1, E2 = J / r1["sigma1"], J / r1["sigma2"]
print(f"   E1 = {E1:.6g} V/m, E2 = {E2:.6g} V/m, J = {J:.6g} A/m^2")

# C4
A0 = design_matrix(x, d, L, J, offset=False)
for fi in (True, False):
    m = LinearRegression(fit_intercept=fi).fit(A0, v)
    s1, s2 = 1 / m.coef_[0], 1 / m.coef_[1]
    print(f"C4 LinearRegression(fit_intercept={fi}): sigma1={s1:.6g}, sigma2={s2:.6g},"
          f" intercept={m.intercept_:.6g}")

json.dump({"E1": E1, "E2": E2, "sigma1": r1["sigma1"], "sigma2": r1["sigma2"], "v0": r1["v0"]},
          open("part_c_values.json", "w"), indent=2)
