# Week 01 — Least squares on a two-layer composite bar

**Name:** Chandra Jyoti  
**Roll number:** 250298  
**Dataset:** `250298_ChandraJyoti.npz`  
**Project:** ERT Damage Detection, EEA Winter Projects 2026–27

## Part A — Physics

**A1.** In steady state, charge conservation gives ∇·J = 0. The sides are insulated and the cross-sectional area is constant, so current flows only along x and dJ/dx = 0. Thus J = I/A is the same in both layers.

**A2.** With ideal electrical contact, the potential φ and normal current density J are continuous across x = d. The electric field E = −dφ/dx = J/σ generally jumps when σ changes. Therefore E₂/E₁ = σ₁/σ₂ (E is continuous in the special case of equal conductivities).

## Part C — Fit and explain

My dataset contains 25 voltage measurements, with L = 0.100 m, d = 0.0563 m, A = 0.0001 m², I = 0.001 A, J = 10 A/m² and noise standard deviation s = 0.005 V (5 mV). There are 11 probes in layer 1 and 14 in layer 2.

The forward model is linear in resistivity ρ = 1/σ. The two design-matrix columns are J max(d − x, 0) and J [L − max(x, d)]. For the offset model, a column of ones is appended. Least squares minimizes the squared difference between measured and predicted voltages. The first two fitted coefficients are resistivities, whose reciprocals give conductivities. Residuals are defined as measured voltage minus fitted voltage.

### C1. Fit without an offset

| Quantity | Value |
|---|---:|
| σ₁ | 0.530145054 S/m |
| σ₂ | 0.135517646 S/m |
| Residual RMS | 0.015527582 V (15.528 mV) |

![Residuals without an offset](figures/residuals_2param.png)

### C2. Residual pattern

The residuals exhibit a position-dependent pattern rather than purely random scatter. On the layer-1 side of the interface, the residual at x = 0.04138 m is −16.66 mV and at x = 0.05211 m it reaches −19.23 mV (3.85 times the noise standard deviation in magnitude). Ten of the fourteen layer-2 residuals are positive, with a mean of +11.72 mV. Near the grounded end the residuals reach +37.48 mV at x = 0.08980 m and +37.40 mV at x = 0.09474 m, approximately 7.5 times the 5 mV noise scale. The overall RMS is 15.53 mV, or 3.11 times the expected noise standard deviation.

The negative residuals near the interface and large positive residuals near the grounded end suggest that the model is missing a systematic term. Without an offset, the model is forced to predict zero at x = L and changes its fitted slopes to partially compensate for the measurement baseline.

### C3. Fit with an offset

| Quantity | Value |
|---|---:|
| σ₁ | 0.516221441 S/m |
| σ₂ | 0.138289075 S/m |
| v₀ | 0.044744081 V (44.744 mV) |
| Residual RMS | 0.004489264 V (4.489 mV) |
| E₁ = J/σ₁ | 19.371531699 V/m |
| E₂ = J/σ₂ | 72.312292088 V/m |

![Residuals with an offset, same scale as C1](figures/residuals_3param.png)

![Residuals with an offset, zoomed to the noise scale](figures/residuals_3param_zoom.png)

The residual RMS decreases from 15.528 to 4.489 mV, a reduction of approximately 71.1%. The residuals now range from −9.12 to +9.51 mV and the large positive trend near the grounded end is substantially removed: the final probe at x = 0.09474 m has a residual of just +0.43 mV. The RMS is 0.898 times the specified noise standard deviation. Under independent equal-variance measurement errors and a correct full-rank model, the expected residual mean square is (25 − 3)/25 times the noise variance, since three parameters have been estimated from the same observations.

The three-parameter fit is more trustworthy because it accounts for the apparent constant voltage bias and brings residuals close to the supplied noise level while removing the obvious systematic pattern. The intercept represents an additive measurement baseline, not a change in the physical ground condition. The residual plot alone does not prove that the remaining errors are independent Gaussian noise.

### C4. scikit-learn comparison

Using `LinearRegression()` on the two-column design matrix gives resistivities ρ₁ = 1.937153170 Ω·m and ρ₂ = 7.231229209 Ω·m, with an intercept of 0.044744081 V. The reciprocals are σ₁ = 0.516221441 S/m and σ₂ = 0.138289075 S/m. These values agree with the three-parameter model because `fit_intercept=True` is the default. Setting `fit_intercept=False` instead recovers the two-parameter fit. Both agreements are checked in the analysis script.

## Part D — Predict, then check

The proposed prediction in `predictions.md` is that doubling the probe noise standard deviation will approximately double the spread (standard deviation) of the estimated conductivity σ̂₁. Least-squares resistivity is linear in the measured voltages, and the reciprocal transformation is approximately linear for small perturbations around the fitted resistivity.

For the experiment, the three-parameter fitted voltage at each original probe position is taken as the noise-free measurement model, including the estimated offset. For each noise scale I generate 500 independent datasets by adding zero-mean Gaussian noise to those voltages, fit each dataset with the offset included, convert the first fitted resistivity to conductivity, and calculate the sample standard deviation of the 500 conductivity estimates (`ddof=1`). The random generator uses seed 42; the two ensembles use successive independent draws.

| Probe noise SD | Number of fits | Sample SD of σ̂₁ |
|---|---:|---:|
| 0.005 V | 500 | 0.002025961 S/m |
| 0.010 V | 500 | 0.004099011 S/m |

Observed ratio = 0.004099011 / 0.002025961 ≈ 2.02324. This is approximately 1.16% above the predicted ratio of 2, supporting the proposed prediction. A finite sample of 500 simulations introduces random variation, and the reciprocal transformation from resistivity to conductivity is not exactly linear. For fixed full-rank design matrix M, the covariance of the least-squares coefficient vector is s²(MᵀM)⁻¹ under independent equal-variance errors. Doubling s doubles the coefficient standard deviations. The first-order approximation Δσ₁ ≈ −Δρ₁/ρ₁² explains the approximately doubled spread of conductivity.

## Part E — AI use and hygiene

ChatGPT was used to draft the physics explanations and Python implementations, compute dataset-specific least-squares estimates, create residual plots, and run the reproducible noise experiment. The earlier AI-generated assignment package for a different dataset initially inferred incorrect function interfaces (including a tuple rather than a dictionary from `fit_bar`) and JSON keys; the implementation used here was corrected against the official starter and answer template. The script was also changed to use this dataset's ID and residual range instead of the previous student's. Local tests checked both offset settings, both least-squares solvers and the exact JSON keys. The proposed prediction text was prepared before this dataset-specific simulation was run, but the AI-assisted simulation was already completed before any prediction commit in my own GitHub fork was verified. This is not evidence of a student prediction-first commit, and the mentor should assess Part D accordingly.

## Reproducing the results

Install `numpy`, `matplotlib` and `scikit-learn`. From this submission folder, run `python analysis.py` (assuming the official repository layout) or `python analysis.py /path/to/250298_ChandraJyoti.npz`. The script prints the fit results and Monte Carlo standard deviations, and regenerates `answers.json` and the figures. The dataset is already in the assignment repository and is not included in the submission folder.
