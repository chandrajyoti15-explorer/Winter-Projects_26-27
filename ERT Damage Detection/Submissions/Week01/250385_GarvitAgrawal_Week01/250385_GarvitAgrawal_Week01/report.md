# Week 1 report: 250385_GarvitAgrawal

Data: 25 probes, d = 0.0423 m, L = 0.1 m, A = 1×10⁻⁴ m², I = 2 mA, so J = I/A = 20 A/m². noise_std = 5 mV.

## Part A: Physics

**A1.** In steady state, charge does not accumulate anywhere, so ∇·J = 0. The sides are insulated, so J has only an x-component, and ∇·J = dJ/dx = 0. J is therefore constant along the whole bar and across the interface, so J = I/A in both layers.

**A2.** The potential φ is continuous at x = d (a jump would mean an infinite field). The normal current density J is continuous (A1). The field E jumps because J = σE and σ changes: σ1E1 = σ2E2, so **E2/E1 = σ1/σ2**. φ(x) is continuous but has a kink (a change of slope) at x = d.

## Part C: Fit and explain

**C1.** Fit without offset (`offset=False`): **σ1 = 0.5962 S/m, σ2 = 0.1668 S/m**. The residual RMS is 19.76 mV.

![residuals, no offset](figures/residuals_2param.png)

**C2.** The residuals are not random noise. They form a clear V shape whose lowest point is at the interface:

- From x ≈ 0.016 m the residuals fall steadily, from about +10 mV to the minimum of **−21.4 mV at the probe just left of x = d = 0.0423 m**.
- Right of the interface they rise almost linearly, crossing zero near x ≈ 0.056 m and reaching **+46.4 mV at the last probe (x ≈ 0.097 m)**.
- The mean residual is −4.3 mV for x < d and +12.7 mV for x ≥ d.
- Across all 25 probes the residuals change sign only **4 times**. Independent noise would give about 12 sign changes.
- The RMS of 19.76 mV is **3.95× noise_std** (5 mV), and most points lie well outside the ±5 mV band.

This pattern is what a missing constant would produce. Both model columns are zero at x = L, so the no-offset model is forced to read 0 V at the grounded end. The data near x = L sits about 50 mV above that, which is where the largest residual (+46 mV) appears. To pull the line up, the fit has to distort ρ1 and ρ2. Because ρ2 only controls the slope right of d, the misfit is shared out as a V with its corner at the interface.

**C3.** Fit with offset (`offset=True`): **σ1 = 0.5840 S/m, σ2 = 0.1686 S/m, v0 = 56.04 mV**. The **residual RMS is 4.756 mV**, which is 0.95 × noise_std.

![residuals, with offset](figures/residuals_3param.png)

The residuals now scatter around zero with no trend and no feature at x = d. They change sign 8 times, range from about −9 to +9 mV, and most lie within the ±5 mV band. An RMS slightly below noise_std is expected after fitting 3 parameters to 25 points: 5 mV × √(22/25) ≈ 4.69 mV, and I got 4.76 mV.

The fitted v0 = 56 mV matches the size of the C2 residual near x = L (+46 mV). This is the constant the 2-parameter model was missing, for example a reference or contact offset in the voltmeter.

I trust the offset model, for three reasons. Its residuals look like pure noise of the stated size. The 2-parameter residuals are 4× too large and strongly structured. And leaving out v0 biased the conductivities: σ1 came out 2.1% too high and σ2 1.1% too low.

**C4.** scikit-learn's `LinearRegression()` with default settings, fitted on `design_matrix(..., offset=False)`, gives σ1 = 0.5840 S/m and σ2 = 0.1686 S/m, with intercept = 0.05604 V. This **agrees with my offset fit** to about 12 significant figures, and the intercept is exactly my v0. The setting responsible is **`fit_intercept=True`** (the default). sklearn adds its own constant column, so it fits v0 even though the design matrix I passed had only two columns.

**Fields (offset fit):** E1 = J/σ1 = **34.25 V/m** and E2 = J/σ2 = **118.64 V/m**. The ratio E2/E1 = 3.464 = σ1/σ2, as A2 requires.

## Part D: Predict, then check

Prediction (committed first in `predictions.md`): the spread of σ̂1 roughly doubles.

Monte Carlo (500 datasets at my 25 probe positions, truth = offset fit, refit with `offset=True`, `rng = np.random.default_rng(0)`):

| noise | std(σ̂1) |
|---|---|
| noise_std = 5 mV | **0.001991 S/m** (0.34 % of σ1) |
| 2 × noise_std = 10 mV | **0.003597 S/m** (0.62 % of σ1) |
| ratio | **1.807** |

![Monte Carlo](figures/monte_carlo_sigma1.png)

**Comparison with my prediction.** I predicted a factor of 2 and got 1.807, which is about 10 % low. So the spread clearly grew, roughly in proportion to the noise, but not by exactly 2. My prediction also said the 1/ρ nonlinearity might push the ratio slightly *above* 2. The result went the other way, so that effect cannot explain the difference.

To find out whether the difference is real or just Monte Carlo luck, I did two checks:

- **Linear error propagation.** Cov(ρ̂) = noise_std² (GᵀG)⁻¹ and δσ1 ≈ σ1² δρ1. This gives std(σ̂1) = 0.001896 S/m at 5 mV and 0.003792 S/m at 10 mV, a ratio of exactly 2. My 5 mV Monte Carlo value (0.001991) is 5 % above this, and my 10 mV value (0.003597) is 5 % below. The two errors point in opposite directions, so together they shrink the ratio.
- **Sampling error.** A standard deviation estimated from 500 samples has a relative error of about 1/√(2·499) ≈ 3.2 %, so a ratio of two such estimates has an error of about 4.5 %. Rerunning the same experiment with 20 different seeds gave ratios with mean **1.994** and spread **0.096**, ranging from 1.81 to 2.22. Seed 0 happened to be the lowest of the 20. With 20 000 datasets the ratio was **1.988**.

**What I learned.** The doubling is correct for this problem: the estimator is linear in the data and the errors are tiny (< 1 % of σ1), so the 1/ρ curvature is negligible. The 1.807 I first saw was sampling noise from using only 500 samples. Comparing two noisy Monte Carlo estimates needs an error bar of its own before any deviation is read as physics. If I had trusted a single run, I would have wrongly concluded that the spread grows more slowly than the noise.

## Part E: AI use

I used Claude (Anthropic) to fill in the four functions in `week01.py`, to write `run_week01.py` (fits, residual plots, sklearn check, Monte Carlo), and to draft this report from the script's printed output. I checked the numbers against the plots myself.

Things it got wrong or that I had to change:
- Before I gave it the official template, it guessed the function names and signatures, and they were wrong. Its `design_matrix` took `(x, d, L, area, current, offset)` instead of `(x, d, L, J, offset)`, and its `fit_bar` returned a tuple instead of a dict. It also guessed the `answers.json` keys (it included `residual_rms_2param` and left out the sklearn keys). I had to give it the template and have both files rewritten.
- The template's `fit_bar` defaults to `offset=True`, so the no-offset fit in C1 has to pass `offset=False` explicitly. Otherwise C1 would silently become the offset fit.
- The first Monte Carlo run gave a ratio of 1.81. A single run could have been written up as "the spread grows less than linearly". I checked it against linear error propagation and repeated runs with different seeds before writing Part D.
