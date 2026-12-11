"""Reproduce the report, JSON and residual plots using the assigned NPZ.

Run: python analysis.py [path/to/250298_ChandraJyoti.npz]
Requires numpy, matplotlib, scikit-learn.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from week01 import design_matrix, solve_lstsq, fit_bar

HERE = Path(__file__).resolve().parent
ID = '250298_ChandraJyoti'


def default_data_path():
    # Works from ERT Damage Detection/Submissions/Week01/<ID>_Week01/.
    return HERE.parents[2] / 'Assignments' / 'Week01' / 'data' / (ID + '.npz')


def fit(M, v):
    p = solve_lstsq(M, v)
    return p, v - M @ p


def rms(r):
    return float(np.sqrt(np.mean(r ** 2)))


def residual_plot(x, r, d, noise_std, title, path, limit):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout='constrained')
    ax.axhspan(-noise_std * 1000, noise_std * 1000, color='#d9e6ef',
               alpha=0.8, label='±1 noise SD')
    ax.axhline(0, color='#444444', lw=1)
    ax.axvline(d, color='#bb502b', ls='--', lw=1.5,
               label=f'Interface d = {d:.4f} m')
    ax.scatter(x, 1000*r, s=35, color='#174a73', zorder=3,
               label='Measured − fitted')
    ax.set(xlabel='Probe position x (m)', ylabel='Residual (mV)',
           title=title, ylim=(-limit, limit))
    ax.grid(alpha=0.2)
    ax.legend(loc='upper left', fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', nargs='?', type=Path, default=default_data_path())
    args = parser.parse_args()
    if args.data.name != ID + '.npz':
        raise ValueError(f'Use only your assigned dataset: {ID}.npz')
    with np.load(args.data, allow_pickle=False) as D:
        x, v = D['x'], D['v']
        d, L, area, current, noise_std = (float(D[k]) for k in
                                         ('d', 'L', 'area', 'current', 'noise_std'))
    J = current / area
    M2 = design_matrix(x, d, L, J, offset=False)
    M3 = design_matrix(x, d, L, J, offset=True)
    p2, r2 = fit(M2, v)
    p3, r3 = fit(M3, v)
    result2 = fit_bar(x, v, d, L, current, area, offset=False)
    result3 = fit_bar(x, v, d, L, current, area, offset=True)
    s2 = np.array([result2['sigma1'], result2['sigma2']])
    s3 = np.array([result3['sigma1'], result3['sigma2']])
    np.testing.assert_allclose(s2, 1 / p2[:2])
    np.testing.assert_allclose(s3, 1 / p3[:2])
    lr = LinearRegression().fit(M2, v)
    np.testing.assert_allclose(lr.coef_, p3[:2], rtol=1e-10)
    np.testing.assert_allclose(lr.intercept_, p3[2], rtol=1e-10)
    lr_no = LinearRegression(fit_intercept=False).fit(M2, v)
    np.testing.assert_allclose(lr_no.coef_, p2, rtol=1e-10)

    # Part D: independent ensembles of 500 Gaussian-noise realisations.
    # Prediction text was prepared before this dataset-specific simulation;
    # this does not establish a prediction-first commit in the student fork.
    rng = np.random.default_rng(42)
    truth = M3 @ p3
    spreads = []
    for multiplier in (1, 2):
        estimates = np.empty(500)
        for i in range(500):
            fake_v = truth + rng.normal(0, multiplier * noise_std, size=x.size)
            estimates[i] = fit_bar(x, fake_v, d, L, current, area)['sigma1']
        spreads.append(float(np.std(estimates, ddof=1)))
    print('Part D: sample SDs (S/m) and ratio:', spreads, spreads[1]/spreads[0])

    # Exact keys from the official answers_template.json; SI units.
    answers = {
        'sigma1_2param': float(s2[0]),
        'sigma2_2param': float(s2[1]),
        'sigma1': float(s3[0]),
        'sigma2': float(s3[1]),
        'v0': float(p3[2]),
        'residual_rms_3param': rms(r3),
        'sigma1_sklearn': float(1 / lr.coef_[0]),
        'sigma2_sklearn': float(1 / lr.coef_[1]),
        'E1': float(J / s3[0]),
        'E2': float(J / s3[1]),
    }
    (HERE / 'answers.json').write_text(json.dumps(answers, indent=2) + '\n')
    figures = HERE / 'figures'
    figures.mkdir(exist_ok=True)
    # Identical vertical scales for direct comparison; an additional zoom
    # reveals the noise-scale variation of the offset fit.
    limit = float(np.ceil(max(np.abs(r2).max(), np.abs(r3).max()) * 1000 / 5) * 5 + 5)
    residual_plot(x, r2, d, noise_std, 'Two-parameter fit (no voltage offset)',
                  figures / 'residuals_2param.png', limit)
    residual_plot(x, r3, d, noise_std, 'Three-parameter fit (with voltage offset)',
                  figures / 'residuals_3param.png', limit)
    residual_plot(x, r3, d, noise_std, 'Three-parameter residuals — zoomed',
                  figures / 'residuals_3param_zoom.png', max(15, float(np.ceil(np.abs(r3).max()*1000/5)*5+5)))
    print(json.dumps(answers, indent=2))
    print('sklearn coefficients:', lr.coef_, 'intercept:', lr.intercept_)
    print('Residual extrema (mV):', r2.min()*1000, r2.max()*1000, r3.min()*1000, r3.max()*1000)
    print('Predicted E2/E1:', s3[0]/s3[1])


if __name__ == '__main__':
    main()
