from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, fit_bar

HERE = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent.parent / "Assignments" / "Week01" / "data" / "250221_AryanVats.npz"
with np.load(path, allow_pickle=False) as data:
    x, v = data["x"], data["v"]
    d, L, current, area, noise = [float(data[k]) for k in ("d", "L", "current", "area", "noise_std")]
J = current / area
fits = {}
(HERE / "figures").mkdir(exist_ok=True)
for offset in (False, True):
    f = fit_bar(x, v, d, L, current, area, offset)
    A = design_matrix(x, d, L, J, offset)
    theta = [1 / f["sigma1"], 1 / f["sigma2"]] + ([f["v0"]] if offset else [])
    predicted = A @ theta
    residual = v - predicted
    rms = float(np.sqrt(np.mean(residual**2)))
    fits[offset] = (f, predicted, residual, rms)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x, residual * 1000, label="Probe residuals")
    ax.axvline(d, color="darkorange", linestyle="--", label="Layer interface")
    ax.axhline(0, color="gray", linewidth=1)
    ax.set(xlabel="Position x (m)", ylabel="Residual (mV)", title=f"Residuals: offset={offset}, RMS={rms*1000:.3f} mV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "figures" / ("residuals_3param.png" if offset else "residuals_2param.png"), dpi=160)
    plt.close(fig)
f2, _, r2, rms2 = fits[False]
f3, truth, r3, rms3 = fits[True]
model = LinearRegression().fit(design_matrix(x, d, L, J, False), v)
answers = {"sigma1_2param": f2["sigma1"], "sigma2_2param": f2["sigma2"],
           **f3, "residual_rms_3param": rms3,
           "sigma1_sklearn": float(1/model.coef_[0]), "sigma2_sklearn": float(1/model.coef_[1]),
           "E1": J/f3["sigma1"], "E2": J/f3["sigma2"]}
(HERE / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
# Part D: simulate independent Gaussian probe noise with a fixed seed.
rng = np.random.default_rng(42)
spreads = []
for scale in (noise, 2*noise):
    estimates = [fit_bar(x, truth + rng.normal(0, scale, size=len(x)), d, L, current, area, True)["sigma1"] for _ in range(500)]
    spreads.append(float(np.std(estimates, ddof=1)))
print(json.dumps(answers, indent=2))
print("Part D standard deviations (S/m):", spreads, "ratio:", spreads[1]/spreads[0])
