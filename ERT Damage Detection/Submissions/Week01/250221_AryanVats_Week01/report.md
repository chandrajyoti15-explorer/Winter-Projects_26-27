# Week 01 — Least squares on a two-layer composite bar
Aryan Vats (250221)

## A. Physics
**A1.** Charge conservation under steady conditions gives ∇·J = 0. With insulated sides and one-dimensional current flow, dJ/dx = 0. The cross-sectional area is constant, so J = I/A is the same in both layers.

**A2.** Potential φ and normal current density J are continuous at the interface. The electric field E generally jumps because J = σE. Thus E2/E1 = σ1/σ2.

## C. Fit and explain
**C1.** The two-parameter fit (no offset) gives σ1 = 0.550183 S/m and σ2 = 0.0548692 S/m.

![Two-parameter residuals](figures/residuals_2param.png)

**C2.** The residuals are not simply random noise. Their mean is −3.09 mV in layer 1 and +16.24 mV in layer 2. The residual near x = 0.0950 m reaches +53.65 mV, while the minimum is −16.83 mV near the interface. The RMS is 16.69 mV, over three times the stated noise standard deviation of 5 mV.

**C3.** Including a constant offset gives σ1 = 0.541273 S/m, σ2 = 0.0554198 S/m and v0 = 0.0653302 V. The residual RMS decreases to 0.00506623 V (5.066 mV), close to the stated 5 mV noise. Residuals range from −8.69 to +8.85 mV, and layer means are +0.29 and −0.52 mV. I trust this model more because the systematic residual pattern is greatly reduced and the remaining errors are consistent in size with the probe noise.

![Three-parameter residuals](figures/residuals_3param.png)

**C4.** Default scikit-learn LinearRegression gives σ1 = 0.541273 S/m and σ2 = 0.0554198 S/m. It agrees with the offset fit because fit_intercept=True by default, fitting a constant even when the design matrix has only two columns.

With J = 10 A/m², E1 = 18.47498 V/m and E2 = 180.44089 V/m.

## D. Predict, then check
The prediction was that doubling noise approximately doubles the spread of σ1. Using the fitted offset model as truth, 500 independent Gaussian-noise datasets were generated at each noise level (seed 42), and the sample standard deviation of the fitted σ1 values was calculated.

| Probe noise SD | Estimated σ1 SD (S/m) |
|---|---:|
| 5 mV | 0.00180417 |
| 10 mV | 0.00371225 |

The ratio is 2.058, close to the predicted factor of two. The small difference is consistent with finite Monte Carlo sampling and the nonlinear conversion σ1 = 1/ρ1. The experiment supports the approximate scaling prediction.

## E. AI use and hygiene
ChatGPT helped derive the physics, implement the NumPy functions, calculate the fits, generate plots and prepare this report. An initial AI explanation of the noise scaling needed qualification: it is exact for the linear resistivity estimate but only approximate for conductivity because of the reciprocal transformation. The numerical experiment checks this distinction.

## Reproduction
From this folder, run `python analysis.py` with NumPy, Matplotlib and scikit-learn installed. The script uses my assigned dataset in the original Assignments/Week01/data folder. An alternate dataset path can be supplied as the first command-line argument.
