# Week 1: Least squares on a two-layer composite bar

**ID:** 250361_DivyanshGarg

## Experimental parameters (from my data file)

- Bar length L = 0.1 m, interface at d = 0.0556 m, grounded end at x = L
- Cross-section A = 1e-4 m², current I = 0.002 A, so J = I/A = 20 A/m²
- Probe noise standard deviation: noise_std = 0.005 V (5 mV), 25 probes

## Part A: Physics

**A1. Why J is the same in both layers.** In steady state, with no current sources, charge conservation gives ∇·J = 0. The sides of the bar are insulated, so no current leaks out and the current flows only along x. Then ∇·J = 0 reduces to dJ/dx = 0, so J is constant along the whole bar, including across the interface. Both layers carry the same J = I/A.

**A2. What is continuous and what jumps at x = d.** The voltage φ and the current density J are continuous at x = d. The electric field E jumps.

- φ is continuous: from the given formula, φ(d⁻) = Jρ₁·(d − d) + Jρ₂(L − d) = Jρ₂(L − d), and φ(d⁺) = Jρ₁·0 + Jρ₂(L − d) = Jρ₂(L − d). The two limits are equal.
- J is continuous because of A1.
- E = J/σ, and J is the same on both sides while σ changes from σ₁ to σ₂, so E jumps. Their ratio is

  E₂/E₁ = (J/σ₂)/(J/σ₁) = σ₁/σ₂.

## Part C: Fit and explain

### C1. Fit without offset (`offset=False`)

σ₁ = 1.2484 S/m and σ₂ = 0.2117 S/m. The residual RMS is 39.52 mV, and the residuals range from −111.6 mV to +30.9 mV.

![Residuals without offset](figures/residuals_offset_False.png)

### C2. Are the residuals random?

No, there is a clear pattern.

- Near x = 0 the residuals are about −14 mV. They rise to a maximum of about +31 mV at x ≈ 0.052 m (just left of the interface at d = 0.0556 m).
- Right of the interface they fall steadily, reaching about −108 mV and −112 mV at the last two probes (x ≈ 0.096 m and 0.097 m).
- The mean residual is +8.5 mV for the 14 probes with x < d and −40.7 mV for the 11 probes with x ≥ d.
- The RMS of 39.5 mV is about 8 times noise_std = 5 mV. Random noise could not give this, so the model is missing something systematic.

### C3. Fit with offset (`offset=True`)

σ₁ = 1.3166 S/m, σ₂ = 0.2045 S/m and v₀ = −0.1174 V. The residual RMS is 4.29 mV, and the residuals range from −6.6 mV to +9.9 mV.

![Residuals with offset](figures/residuals_offset_True.png)

The residuals now scatter around zero with no trend and no change at x = d. The RMS (4.29 mV) is close to noise_std (5.00 mV). It is slightly below it, which is expected because 3 fitted parameters use up some of the 25 data points. I trust the offset model, because adding the single constant v₀ removes the systematic pattern and leaves only noise-sized residuals. The offset means every probe reading is shifted by about −117 mV.

### C4. scikit-learn `LinearRegression()`

Fitting `LinearRegression()` with default settings on `design_matrix(..., offset=False)` gives σ₁ = 1.3166 and σ₂ = 0.2045, with intercept −0.1174. This agrees with my **offset** fit, not the no-offset fit. The setting responsible is `fit_intercept=True` (the default), which adds a constant term to the model, the same as my v₀. With `fit_intercept=False` it gives σ₁ = 1.2484 and σ₂ = 0.2117, matching my no-offset fit.

### Electric fields (from the offset fit)

E₁ = J/σ₁ = 15.19 V/m and E₂ = J/σ₂ = 97.82 V/m. Their ratio is E₂/E₁ = 6.44, which equals σ₁/σ₂, as A2 says.

## Part D: Predict, then check

**Prediction** (committed first in `predictions.md`): if the probe noise doubled, the spread of my σ₁ estimate would double, because the noise enters the estimate directly.

**Check.** I treated my offset fit as the truth, made 500 fake datasets at my probe positions with Gaussian noise, fitted each with `offset=True`, and took the standard deviation of the 500 values of σ̂₁ (random seed 0).

| Noise | Std of σ̂₁ [S/m] | Mean of σ̂₁ [S/m] |
|---|---|---|
| noise_std (5 mV) | 0.00609 | 1.3166 |
| 2 × noise_std (10 mV) | 0.01150 | 1.3179 |

The ratio is 0.01150 / 0.00609 = 1.89.

**What I learned.** My prediction was right in substance: doubling the noise roughly doubles the spread. For a linear least-squares fit the covariance of the estimates is noise² × (AᵀA)⁻¹, so the standard deviation is proportional to the noise and the exact ratio would be 2. The measured ratio of 1.89 is a bit below 2. I believe this is sampling error from using only 500 datasets, since each standard deviation is only known to within a few percent, but I ran only one random seed and did not test this. The mean of σ̂₁ stays close to the fitted value 1.3166 at both noise levels, so the noise does not bias the estimate.

## Part E: AI Use and Hygiene

**How I used AI:** I used AI mainly to clarify mathematical concepts, get suggestions for implementation, and debug parts of the code. I worked through the assignment requirements, studied the least-squares approach, ran and checked the analysis, interpreted the residual plots, and prepared the explanations. I also took technical assistance for the scikit-learn comparison and Part D simulation.

I wrote and committed my Part D prediction before implementing the Part D code.

**What I had to correct:** During initial testing, the AI-generated code used an incorrect file path, which I corrected before running the tests successfully. I also reviewed and modified parts of the initial report draft.

**Hygiene:** All submission files are kept in my own folder, `250361_DivyanshGarg_Week01`. The branch follows the required naming convention, and no unnecessary notebook outputs are included.
