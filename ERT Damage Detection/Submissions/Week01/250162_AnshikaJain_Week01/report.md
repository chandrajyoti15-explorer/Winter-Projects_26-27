# Week 1 report: least squares on a two-layer bar
**ID:** 250162 AnshikaJain

Data: n = 25 probes, d = 5.96 cm, L = 10 cm, A = 1 cm², I = 1 mA (J = 10 A/m²), noise_std = 5 mV.
Everything below is produced by `analysis.py`.

## Part A: Physics

**A1.** In steady state charge cannot build up, so ∇·J = 0. In 1D this is dJ/dx = 0, so J is the same at every x. The bar is insulated on the sides, so all of I passes through every cross-section A, giving J = I/A in both layers, even though σ1 ≠ σ2.

**A2.** φ and J are continuous at x = d. E jumps. A jump in φ would need an infinite field, and a jump in J would make charge pile up at the interface. Since J1 = J2, σ1E1 = σ2E2, so

E2/E1 = σ1/σ2.

For my data σ1/σ2 = 0.846/0.2246 ≈ 3.77, so the field in layer 2 is about 3.8 times that in layer 1.

## Part C: Fit and explain

### C1. Fit without offset (`offset=False`)

| | value |
|---|---|
| σ1 | 0.8013 S/m |
| σ2 | 0.2407 S/m |

![residuals without offset](figures/residuals_2param.png)

### C2. Is the residual random?

No, there is a clear pattern. The residuals run smoothly from about −10 mV at the first probes (x ≈ 0.6–1.2 cm), up to a maximum of +26.5 mV at x ≈ 5.8 cm, just before the interface. They then cross zero near x ≈ 6.4–6.5 cm and fall steadily to −89.5 mV at the last probe (x ≈ 9.66 cm). The mean residual is +6.9 mV for the 15 probes in layer 1 and −45.8 mV for the 10 probes in layer 2. Long runs of the same sign are what a missing model term looks like; random noise would flip sign from point to point. The residual RMS is 37.0 mV, about 7.4 times noise_std (5 mV), and the largest residuals are about 18 times noise_std. The model is missing something.

### C3. Fit with offset (`offset=True`)

| | value |
|---|---|
| σ1 | 0.8460 S/m |
| σ2 | 0.2246 S/m |
| v0 | −0.0953 V (−95.3 mV) |
| residual RMS | 3.62 mV |

![residuals with offset](figures/residuals_3param.png)

The residuals now scatter between about −5 and +7 mV with no visible trend and no break at x = d. The RMS falls from 37.0 mV to 3.62 mV, which is at the noise level (5 mV). It is slightly below 5 mV, as expected: with 25 points and 3 fitted parameters the expected RMS is about 5·√(22/25) ≈ 4.7 mV, and 3.6 mV is a plausible draw. I trust the offset model: its residuals look like noise of the stated size, whereas the no-offset residuals have a clear structure. A constant offset of −95 mV, nearly 20 times noise_std, is something the first model cannot represent, and it pulled σ1 and σ2 off by about 5% and 7%. (A small residual alone would not prove the model right, but a patterned residual proves the first model wrong.)

### C4. scikit-learn `LinearRegression()` on `design_matrix(..., offset=False)`

σ1 = 0.84595 S/m, σ2 = 0.22458 S/m. These match my **offset (3-parameter) fit**, not the no-offset fit.
The reason is the default `fit_intercept=True`: sklearn adds its own free constant to every prediction, which is the same as my v0 column. Its `intercept_` is −0.09527 V, equal to my v0. With `LinearRegression(fit_intercept=False)` I get σ1 = 0.8013, σ2 = 0.2407, which reproduces the no-offset fit.

### Fields (offset fit)
E1 = J/σ1 = 11.82 V/m, E2 = J/σ2 = 44.53 V/m. E2/E1 = 3.77 = σ1/σ2.

## Part D: Predict, then check

**Prediction (committed first in `predictions.md`):** doubling the noise doubles the spread of σ1.

**Simulation** (truth = offset fit, 500 datasets, same probe positions, fixed seed):

| noise | std of σ̂1 |
|---|---|
| noise_std = 5 mV | 0.00500 S/m |
| 2 × noise_std = 10 mV | 0.01000 S/m |

The ratio is 2.001, so the prediction held. What I learned: the fit is linear in the data, so the spread scales with the noise. The 1/ρ conversion is non-linear, but the spread is only about 0.6% of σ1, so it is effectively linear there. That would stop being true if the spread became comparable to ρ1. As a cross-check, the linear-theory value from (AᵀA)⁻¹σ²/ρ1⁴ is 0.00486 S/m, within 3% of the simulation.

## Part E: AI use

I used an AI assistant to help structure the NumPy vectorization in `design_matrix` (`np.maximum` and `np.column_stack`), draft the Matplotlib boilerplate for the shaded `±noise_std` residual plots in `analysis.py`, and check the clarity of my mathematical explanations in Parts A and D.

**One thing it got wrong / I had to fix:** When initially setting up the `scikit-learn` check in Part C4, the suggested snippet passed `A3` (the 3-column matrix including the ones column) into `LinearRegression()` with its default settings. Because `fit_intercept=True` already adds a constant intercept column automatically, passing `A3` introduced collinearity with the ones column and caused the third coefficient to become zero while shifting the intercept. I caught this by re-reading the prompt instructions carefully, switched the input to `A2` (`offset=False`), and verified that `m.intercept_` matched my fitted `v0`.