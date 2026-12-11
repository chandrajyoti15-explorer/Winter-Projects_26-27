"""
Week 1 analysis: C1-C4 (default) and Part D (--partd).

Run from inside your "<ID>_Week01" folder, next to week01.py:
    python analysis.py path/to/<ID>.npz            # Parts C1-C4, writes answers.json + figures/
    python analysis.py path/to/<ID>.npz --partd    # Part D. Run ONLY after predictions.md is committed.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from week01 import design_matrix, fit_bar


def predict(x, d, L, J, sigma1, sigma2, v0):
    return design_matrix(x, d, L, J, offset=True) @ np.array([1 / sigma1, 1 / sigma2, v0])


def rms(r):
    return float(np.sqrt(np.mean(np.square(r))))


def plot_resid(x, r, d, title, fname):
    o = np.argsort(x)  # x is not sorted in the data file, sort so the line does not zigzag
    plt.figure(figsize=(6, 3.5))
    plt.plot(x[o], r[o] * 1e3, "o-", ms=4)
    plt.axhline(0, color="gray", lw=0.8)
    plt.axvline(d, color="r", ls="--", label="interface x = d")
    plt.xlabel("x [m]")
    plt.ylabel("residual v - v_hat [mV]")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--partd", action="store_true")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    D = np.load(a.npz)
    x, v = D["x"], D["v"]
    d, L, area, I = (float(D[k]) for k in ("d", "L", "area", "current"))
    noise = float(D["noise_std"])
    J = I / area
    figs = os.path.join(a.out, "figures")
    os.makedirs(figs, exist_ok=True)

    # C1: no offset
    f2 = fit_bar(x, v, d, L, I, area, offset=False)
    r2 = v - predict(x, d, L, J, f2["sigma1"], f2["sigma2"], 0.0)
    plot_resid(x, r2, d, "Residuals, offset=False", os.path.join(figs, "resid_2param.png"))

    # C3: with offset
    f3 = fit_bar(x, v, d, L, I, area, offset=True)
    r3 = v - predict(x, d, L, J, f3["sigma1"], f3["sigma2"], f3["v0"])
    plot_resid(x, r3, d, "Residuals, offset=True", os.path.join(figs, "resid_3param.png"))
    E1, E2 = J / f3["sigma1"], J / f3["sigma2"]

    print("=== C1/C2  offset=False ===")
    print(f"sigma1 = {f2['sigma1']:.6g}   sigma2 = {f2['sigma2']:.6g}")
    print(f"residual RMS = {rms(r2)*1e3:.4f} mV | max|res| = {np.abs(r2).max()*1e3:.4f} mV | noise_std = {noise*1e3:.4f} mV")
    left, right = x < d, x >= d
    print(f"mean residual left of d = {r2[left].mean()*1e3:+.4f} mV (n={left.sum()}),  right of d = {r2[right].mean()*1e3:+.4f} mV (n={right.sum()})")
    order = np.argsort(x)
    print("sign changes along x:", int(np.sum(np.diff(np.sign(r2[order])) != 0)), "of", len(x) - 1)

    print("\n=== C3  offset=True ===")
    print(f"sigma1 = {f3['sigma1']:.6g}   sigma2 = {f3['sigma2']:.6g}   v0 = {f3['v0']:.6g} V")
    print(f"residual RMS = {rms(r3)*1e3:.4f} mV | noise_std = {noise*1e3:.4f} mV | ratio = {rms(r3)/noise:.3f}")
    print(f"E1 = {E1:.6g} V/m   E2 = {E2:.6g} V/m   (E2/E1 = {E2/E1:.4f}, sigma1/sigma2 = {f3['sigma1']/f3['sigma2']:.4f})")

    # C4: scikit-learn defaults
    from sklearn.linear_model import LinearRegression
    A2 = design_matrix(x, d, L, J, offset=False)
    m_def = LinearRegression().fit(A2, v)                      # fit_intercept=True by default
    m_off = LinearRegression(fit_intercept=False).fit(A2, v)
    s1_sk, s2_sk = 1 / m_def.coef_[0], 1 / m_def.coef_[1]
    print("\n=== C4  sklearn ===")
    print(f"default:             sigma1 = {s1_sk:.6g}  sigma2 = {s2_sk:.6g}  intercept_ = {m_def.intercept_:.6g}")
    print(f"fit_intercept=False: sigma1 = {1/m_off.coef_[0]:.6g}  sigma2 = {1/m_off.coef_[1]:.6g}")

    answers = {
        "sigma1_2param": f2["sigma1"], "sigma2_2param": f2["sigma2"],
        "sigma1": f3["sigma1"], "sigma2": f3["sigma2"], "v0": f3["v0"],
        "residual_rms_3param": rms(r3),
        "sigma1_sklearn": float(s1_sk), "sigma2_sklearn": float(s2_sk),
        "E1": E1, "E2": E2,
    }
    with open(os.path.join(a.out, "answers.json"), "w") as f:
        json.dump(answers, f, indent=2)
    print("\nWrote answers.json (SI units).")

    if a.partd:
        rng = np.random.default_rng(0)
        clean = predict(x, d, L, J, f3["sigma1"], f3["sigma2"], f3["v0"])
        print("\n=== Part D (500 fake datasets each, truth = offset fit, refit with offset=True) ===")
        std = {}
        for label, k in (("1x noise", 1.0), ("2x noise", 2.0)):
            est = [fit_bar(x, clean + rng.normal(0, k * noise, x.shape), d, L, I, area, True)["sigma1"]
                   for _ in range(500)]
            std[label] = float(np.std(est))
            print(f"{label}: std(sigma1_hat) = {std[label]:.6g}")
        print(f"ratio 2x/1x = {std['2x noise']/std['1x noise']:.3f}")


if __name__ == "__main__":
    main()
