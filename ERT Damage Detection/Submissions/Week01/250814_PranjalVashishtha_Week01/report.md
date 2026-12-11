# Week 1: least squares on a two-layer bar (250814_PranjalVashishtha)

## Part A: Physics

**A1.** In steady state the charge density does not change in time, so ∇·J = −∂ρ_charge/∂t = 0.
The sides are insulated, so J only has an x-component and this reduces to dJ/dx = 0. J is
therefore constant along the whole bar, including across x = d (what flows out of layer 1 must
flow into layer 2), so both layers carry J = I/A even though σ1 ≠ σ2.

**A2.** φ is continuous at x = d (a jump would need an infinite field, and both terms of φ(x) are
continuous there). The normal component of J is continuous (A1). E jumps, because E = J/σ and J is
the same on both sides while σ is not:

E2/E1 = (J/σ2)/(J/σ1) = σ1/σ2 = ρ2/ρ1.

## Part C: Fit and explain

Data: 25 probes, d = 0.0645 m, L = 0.1 m, A = 1e-4 m², I = 2 mA (J = 20 A/m²), noise_std = 5 mV.

**C1.** Fit with `offset=False`: σ1 = 1.388 S/m, σ2 = 0.2632 S/m.
Residual plot: `figures/residuals_no_offset.png`

![residuals, no offset](figures/residuals_no_offset.png)

**C2.** The residuals are not random noise, there is a clear V-shaped pattern with a kink at x = d.
They start near +7 mV at x ≈ 0.006 m, drift down to about −22 mV at x ≈ 0.066 m (just past the
interface), then rise steadily to about +80 mV at x ≈ 0.096 m. For x < d the mean residual is
−3.1 mV, and for x > d it is +22.0 mV. The overall residual RMS is 29.8 mV, about 6 times
noise_std (5 mV). Pure noise would scatter around zero at about ±5 mV with no trend, so the
model is missing something.

**C3.** Fit with `offset=True`:

| quantity | value |
|---|---|
| σ1 | 1.350 S/m |
| σ2 | 0.2738 S/m |
| v0 | 0.0876 V (87.6 mV) |
| residual RMS | 3.80 mV |

![residuals, with offset](figures/residuals_offset.png)

The residuals now scatter between about −10 mV and +8 mV with no visible trend or kink (the
largest one, about −10 mV just after x = d, is only 2 noise_std, which is not unusual for 25
points), and the RMS (3.80 mV) is slightly below noise_std (5 mV). That is expected because the fit has used up 3
parameters on 25 points (the expected RMS is about noise_std·√((25−3)/25) ≈ 4.7 mV). I trust the
offset model: its residuals look like pure noise at the right size, while the 2-parameter model
leaves a structured error of up to 80 mV, because the missing constant gets pushed into σ1 and σ2
(they change from 1.350 and 0.2738 to 1.388 and 0.2632 when v0 is left out).

**C4.** scikit-learn `LinearRegression()` on `design_matrix(..., offset=False)` gives
σ1 = 1.3502, σ2 = 0.27383, intercept = 0.0876 V. This agrees with my **offset=True** fit, not
the offset=False one. The reason is its default `fit_intercept=True`, which adds its own constant
column even though I passed the 2-column matrix. With `LinearRegression(fit_intercept=False)` it
gives σ1 = 1.3885, σ2 = 0.2632, matching my offset=False fit.

From the offset fit: E1 = J/σ1 = 14.81 V/m, E2 = J/σ2 = 73.04 V/m (E2/E1 = σ1/σ2 ≈ 4.93, as in A2).

## Part D: Predict, then check

Prediction (from `predictions.md`, committed before any Part D code): the spread of σ1-hat
doubles when the noise doubles.

- std(σ1-hat) at noise_std (5 mV) = **0.00554 S/m**
- std(σ1-hat) at 2·noise_std (10 mV) = **0.01061 S/m**
- ratio = **1.917**

(500 datasets each, truth = my offset fit, σ1 = 1.3502 S/m, fixed random seed in `part_d.py`.)

What I learned: my prediction was a factor of 2 and the simulation gave 1.92, about 4% lower.
I do not think this is a real effect. With only 500 datasets, the standard deviation of a
standard-deviation estimate is about 1/√(2·499) ≈ 3% for each run, so a ratio of 1.92 is within
about 2 sampling errors of 2. As a check I computed the linearised value
std(σ1-hat) ≈ σ1² · √[(AᵀA)⁻¹]₁₁ · noise_std, which gives 0.00537 and 0.01074 (ratio exactly 2).
The simulated values are 3% above and 1% below these, which looks like sampling scatter. My
caveat about the 1/ρ nonlinearity would push the ratio *above* 2, not below, and the mean of
σ1-hat only moved from 1.3502 to 1.3514 at double noise (0.1%), so nonlinearity is a tiny effect
here. What I learned: the spread of a linear least-squares estimate scales in proportion to the
measurement noise, and 500 repeats is enough to confirm that only to a few percent.

## Part E: AI use

I used Claude to help with this assignment:
- to write the four functions in `week01.py` and the analysis scripts for Parts C and D;
- to explain what the C4 scikit-learn result means.

**One thing it got wrong :** In its first sketch of `fit_bar`, before it had
seen `week01.py`, the AI guessed the signature and argument order
(`fit_bar(x, v, d, L, area, current)`) and a different return type. The real signature is
`fit_bar(x, v, d, L, current, area, offset=True)` and it returns a dict with `sigma1`, `sigma2`
and `v0`. Because the tests are auto-graded, I replaced the sketch with code written against the
real file, ran it on synthetic data with known conductivities, and checked the results matched.

I ran the scripts on my own data and wrote up the results from my own outputs.
