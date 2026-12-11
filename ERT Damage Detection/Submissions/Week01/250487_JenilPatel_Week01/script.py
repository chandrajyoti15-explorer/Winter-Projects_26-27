from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

SUBMISSION_DIR = (
    Path.cwd()
    if (Path.cwd() / "week01.py").exists()
    else Path("ERT Damage Detection/Submissions/Week01/250487_JenilPatel_Week01").resolve()
)
if str(SUBMISSION_DIR) not in sys.path:
    sys.path.insert(0, str(SUBMISSION_DIR))

from week01 import design_matrix, fit_bar, solve_lstsq, solve_normal  # noqa: E402


def find_npz_path() -> Path:
    candidates = [
        SUBMISSION_DIR.parents[2] / "Assignments/Week01/data/250487_JenilPatel.npz",
        Path.cwd() / "ERT Damage Detection/Assignments/Week01/data/250487_JenilPatel.npz",
        Path.cwd() / "Assignments/Week01/data/250487_JenilPatel.npz",
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    raise FileNotFoundError("Could not find 250487_JenilPatel.npz in expected locations.")


def load_dataset(npz_path: Path) -> dict:
    data = np.load(npz_path)
    return {
        "x": np.asarray(data["x"], dtype=float),
        "v": np.asarray(data["v"], dtype=float),
        "d": float(data["d"]),
        "L": float(data["L"]),
        "area": float(data["area"]),
        "current": float(data["current"]),
        "noise_std": float(data["noise_std"]),
    }


def save_residual_plot(
    x: np.ndarray,
    res_mv: np.ndarray,
    d: float,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, res_mv, s=20, alpha=0.85, label="Residual (v_i - v_hat_i)")
    ax.axvline(d, color="tab:red", linestyle="--", linewidth=1.3, label=f"x = d ({d:.4f} m)")
    ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.7)
    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Residual (mV)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def solve_part_c(dataset: dict, fig_dir: Path) -> dict:
    fig_dir.mkdir(parents=True, exist_ok=True)

    x = dataset["x"]
    v = dataset["v"]
    d = dataset["d"]
    L = dataset["L"]
    area = dataset["area"]
    current = dataset["current"]
    noise_std = dataset["noise_std"]

    J = current / area
    X0 = design_matrix(x, d, L, J, offset=False)
    X1 = design_matrix(x, d, L, J, offset=True)

    theta0_lstsq = solve_lstsq(X0, v)
    theta1_lstsq = solve_lstsq(X1, v)
    theta1_normal = solve_normal(X1, v)

    fit0 = fit_bar(x, v, d, L, current, area, offset=False)
    fit1 = fit_bar(x, v, d, L, current, area, offset=True)

    res0_mv = (v - X0 @ theta0_lstsq) * 1e3
    res1_mv = (v - X1 @ theta1_lstsq) * 1e3

    rms0_v = float(np.sqrt(np.mean((v - X0 @ theta0_lstsq) ** 2)))
    rms1_v = float(np.sqrt(np.mean((v - X1 @ theta1_lstsq) ** 2)))

    save_residual_plot(
        x, res0_mv, d, "Residuals: offset=False", fig_dir / "residuals_offset_false.png"
    )
    save_residual_plot(
        x, res1_mv, d, "Residuals: offset=True", fig_dir / "residuals_offset_true.png"
    )

    E1 = float(J / fit1["sigma1"])
    E2 = float(J / fit1["sigma2"])

    sk_default = LinearRegression().fit(X0, v)
    sk_no_intercept = LinearRegression(fit_intercept=False).fit(X0, v)

    print(f"J = {J:.8g} A/m^2, noise_std = {noise_std:.8g} V ({noise_std * 1e3:.4f} mV)")
    print(f"Max |theta1_lstsq - theta1_normal| = {np.max(np.abs(theta1_lstsq - theta1_normal)):.3e}")

    print("\n--- Part C1 & C2 (offset=False) ---")
    print(f"sigma1 = {fit0['sigma1']:.8g} S/m, sigma2 = {fit0['sigma2']:.8g} S/m")
    print(f"RMS = {rms0_v:.8g} V ({rms0_v * 1e3:.4f} mV), range = [{res0_mv.min():.4f}, {res0_mv.max():.4f}] mV")

    print("\n--- Part C3 (offset=True) ---")
    print(f"sigma1 = {fit1['sigma1']:.8g} S/m, sigma2 = {fit1['sigma2']:.8g} S/m, v0 = {fit1['v0']:.8g} V")
    print(f"RMS = {rms1_v:.8g} V ({rms1_v * 1e3:.4f} mV), range = [{res1_mv.min():.4f}, {res1_mv.max():.4f}] mV")
    print(f"E1 = {E1:.8g} V/m, E2 = {E2:.8g} V/m")

    print("\n--- Part C4 (scikit-learn LinearRegression) ---")
    print(f"Default (fit_intercept=True): coef = {sk_default.coef_}, intercept = {sk_default.intercept_:.8g}")
    print(f"fit_intercept=False         : coef = {sk_no_intercept.coef_}, intercept = {sk_no_intercept.intercept_:.8g}")

    return {
        "J": J,
        "X1": X1,
        "fit0": fit0,
        "fit1": fit1,
        "rms0_v": rms0_v,
        "rms1_v": rms1_v,
        "E1": E1,
        "E2": E2,
    }


def run_mc_sigma1(
    x: np.ndarray,
    v_clean: np.ndarray,
    d: float,
    L: float,
    current: float,
    area: float,
    sigma_noise: float,
    seed: int,
    n_trials: int = 500,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sigma1_samples = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        v_sim = v_clean + rng.normal(0.0, sigma_noise, size=x.shape)
        sigma1_samples[i] = fit_bar(x, v_sim, d, L, current, area, offset=True)["sigma1"]
    return float(np.mean(sigma1_samples)), float(np.std(sigma1_samples, ddof=1))


def solve_part_d(dataset: dict, part_c_out: dict) -> dict:
    x = dataset["x"]
    d = dataset["d"]
    L = dataset["L"]
    area = dataset["area"]
    current = dataset["current"]
    noise_std = dataset["noise_std"]

    X1 = part_c_out["X1"]
    fit1 = part_c_out["fit1"]

    theta_true = np.array(
        [1.0 / fit1["sigma1"], 1.0 / fit1["sigma2"], fit1["v0"]],
        dtype=float,
    )
    v_clean = X1 @ theta_true

    mean_1x, std_1x = run_mc_sigma1(
        x, v_clean, d, L, current, area, noise_std, seed=250487, n_trials=500
    )
    mean_2x, std_2x = run_mc_sigma1(
        x, v_clean, d, L, current, area, 2.0 * noise_std, seed=500974, n_trials=500
    )
    ratio_2x_1x = float(std_2x / std_1x)

    print("\n--- Part D (500-trial Monte Carlo) ---")
    print(f"1x noise ({noise_std:.6g} V): mean(sigma1_hat) = {mean_1x:.8g}, std(sigma1_hat) = {std_1x:.8g}")
    print(f"2x noise ({2.0 * noise_std:.6g} V): mean(sigma1_hat) = {mean_2x:.8g}, std(sigma1_hat) = {std_2x:.8g}")
    print(f"Scaling ratio (2x / 1x)   : {ratio_2x_1x:.4f}")

    return {
        "mean_1x": mean_1x,
        "std_1x": std_1x,
        "mean_2x": mean_2x,
        "std_2x": std_2x,
        "ratio_2x_1x": ratio_2x_1x,
    }


if __name__ == "__main__":
    npz_file = find_npz_path()
    ds = load_dataset(npz_file)
    c_results = solve_part_c(ds, SUBMISSION_DIR / "figures")
    d_results = solve_part_d(ds, c_results)
