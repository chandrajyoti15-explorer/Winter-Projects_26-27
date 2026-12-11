import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import *
from week01 import design_matrix, fit_bar, solve_lstsq

design = design_matrix(probe_positions, interface_position, bar_length, current_density, offset=True)
parameters = solve_lstsq(design, measured_voltage)
residuals_mv = 1000 * (measured_voltage - design @ parameters)

fit = fit_bar(probe_positions, measured_voltage, interface_position, bar_length, current, area, offset=True)
print("fit with offset:", fit)
print("residual RMS (mV):", np.sqrt(np.mean(residuals_mv ** 2)))
print("noise std (mV):", 1000 * noise_std)
print("E1 (V/m):", current_density / fit["sigma1"])
print("E2 (V/m):", current_density / fit["sigma2"])
for position, residual in sorted(zip(probe_positions, residuals_mv)):
    print(f"x = {position:.4f} m   residual = {residual:7.2f} mV")

plt.figure(figsize=(7, 4))
plt.scatter(probe_positions, residuals_mv)
plt.axhline(0, color="gray", linewidth=0.8)
plt.axvline(interface_position, color="red", linestyle="--", label="interface x = d")
plt.xlabel("x (m)")
plt.ylabel("residual (mV)")
plt.title("Residuals, fit with offset")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "c3_residuals_with_offset.png", dpi=150)