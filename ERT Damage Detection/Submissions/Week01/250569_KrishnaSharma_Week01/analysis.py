"""Reproduce Parts C1-C4 and Part D for Week 1.

Run from this folder:
    python analysis.py /path/to/your_own_dataset.npz

The NPZ must contain x, v, d, L, area, current, and noise_std.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, fit_bar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="Path to your own Week01 .npz dataset")
    args = parser.parse_args()

    data = np.load(args.dataset)
    x, v = data["x"], data["v"]
    d, L = float(data["d"]), float(data["L"])
    area, current = float(data["area"]), float(data["current"])
    noise_std = float(data["noise_std"])
    J = current / area

    results = {}
    for offset in (False, True):
        fit = fit_bar(x, v, d, L, current, area, offset=offset)
        A = design_matrix(x, d, L, J, offset=offset)
        theta = np.linalg.lstsq(A, v, rcond=None)[0]
        residuals = v - A @ theta
        rms = float(np.sqrt(np.mean(residuals**2)))
        results[offset] = (fit, residuals, rms)
        print(f"offset={offset}: {fit}, residual RMS={rms:.9g} V")

        suffix = "3param" if offset else "2param"
        title_desc = "three-parameter fit (offset=True)" if offset else "two-parameter fit (offset=False)"
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.scatter(x, residuals * 1000)
        ax.axhline(0, linestyle="--", linewidth=1)
        ax.axvline(d, linestyle=":", linewidth=1.5, label=f"Interface d = {d:.4g} m")
        ax.set_xlabel("Probe position x (m)")
        ax.set_ylabel("Residual (mV)")
        ax.set_title(f"Residuals: {title_desc}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        out = Path("figures")
        out.mkdir(exist_ok=True)
        fig.savefig(out / f"residuals_{suffix}.png", dpi=180)
        plt.close(fig)

    # Part C4: scikit-learn default comparison
    A2 = design_matrix(x, d, L, J, offset=False)
    model = LinearRegression()
    model.fit(A2, v)
    print("sklearn default:", {
        "sigma1_sklearn": float(1.0 / model.coef_[0]),
        "sigma2_sklearn": float(1.0 / model.coef_[1]),
        "v0/intercept": float(model.intercept_),
    })
    print(f"Probe noise standard deviation: {noise_std:.9g} V")

    # Electric fields from the 3-parameter (offset=True) fit
    fit_offset = results[True][0]
    E1 = J / fit_offset["sigma1"]
    E2 = J / fit_offset["sigma2"]
    print(f"Electric fields (offset=True): E1={E1:.9g} V/m, E2={E2:.9g} V/m")

    # Part D: 500-trial Monte Carlo simulation (run AFTER committing predictions.md)
    rng = np.random.default_rng(0)
    A_true = design_matrix(x, d, L, J, offset=True)
    v_clean = A_true @ np.array([
        1.0 / fit_offset["sigma1"],
        1.0 / fit_offset["sigma2"],
        fit_offset["v0"],
    ])

    for factor in (1, 2):
        sim_noise = factor * noise_std
        sigma1_samples = []
        for _ in range(500):
            v_fake = v_clean + rng.normal(0.0, sim_noise, size=x.shape)
            sim_fit = fit_bar(x, v_fake, d, L, current, area, offset=True)
            sigma1_samples.append(sim_fit["sigma1"])
        spread = float(np.std(sigma1_samples))
        print(f"Part D (noise x{factor} = {sim_noise:.9g} V): std(sigma1) = {spread:.9g} S/m")


if __name__ == "__main__":
    main()
