# Week 1 report: least squares on a two-layer bar (250218\_AryanPal)

Data: d = 0.0473 m, L = 0.1 m, A = 1e-4 m², I = 1e-3 A, so J = 10 A/m². noise\_std = 5 mV. 25 probes. Everything below is produced by `analysis.py`.

## Part A: Physics

**A1.** With insulated sides and no charge storage in steady state, ∇·J = 0. In 1D this is dJ/dx = 0, so J is constant along the whole bar, including across x = d. The current entering at x = 0 is I, so J = I/A in both layers.

**A2.** φ is continuous at x = d (otherwise E would be infinite there). J is continuous (A1). E jumps: E = J/σ, so E1 = J/σ1 and E2 = J/σ2, giving

E2/E1 = σ1/σ2.

For my data this is 14.45: the field in layer 2 is about 14 times that in layer 1.

## Part C: Fit and explain

**C1. Fit without offset.** σ1 = 0.689 S/m, σ2 = 0.0594 S/m. Residual RMS = 52.5 mV.

!\[residuals, no offset](figures/residuals\_2param.png)

**C2. Pattern or noise?** Clearly a pattern, not noise. The residuals are not scattered around zero: they climb from about −9 mV at x ≈ 0.003 m to a peak of +77 mV at x ≈ 0.0525 m (just past the interface at d = 0.0473 m), then fall steadily to −108 mV at x ≈ 0.0957 m. The mean residual left of d is +6 mV and right of d is −33 mV (overall mean −22 mV), and the largest |residual| is 108 mV. The RMS of 52.5 mV is about 10.5× noise\_std (5 mV), and the largest residual is about 21× noise\_std. Independent noise could not do that. A systematic shape this large means the model is missing something.

**C3. Fit with offset.** σ1 = 0.838 S/m, σ2 = 0.0580 S/m, v0 = −0.1232 V (−123 mV), residual RMS = 4.77 mV.

!\[residuals, with offset](figures/residuals\_3param.png)

Residuals are now scattered about zero with no trend (range −8.3 to +9.5 mV, no sign pattern either side of x = d). The RMS of 4.77 mV is almost exactly noise\_std = 5 mV (with 25 points and 3 fitted parameters, RMS·√(25/22) = 5.09 mV, also consistent). **I trust the offset model.** Its residuals look like pure noise at the stated level, whereas the no-offset model leaves a systematic 10× noise error. Neglecting v0 biased σ1 by about 18% (0.689 vs 0.838), because the fit was forced to bend ρ1 and ρ2 to absorb a constant shift. Note that the slope in layer 1 is poorly constrained by the no-offset model, which is why σ1 moves most.

**C4. scikit-learn.** `LinearRegression()` on `design\\\_matrix(..., offset=False)` gives σ1 = 0.838, σ2 = 0.0580, which matches my **offset fit** (to \~1e-15). The reason is the default `fit\\\_intercept=True`: sklearn adds its own intercept (−0.1232 V, equal to my v0). Setting `fit\\\_intercept=False` reproduces my no-offset result (σ1 = 0.689, σ2 = 0.0594).

**Fields (offset fit):** E1 = J/σ1 = 11.93 V/m, E2 = J/σ2 = 172.4 V/m (ratio 14.45 = σ1/σ2, as in A2).

## Part D: Predict, then check

**Prediction (from predictions.md, written before any Part D code):** the spread of σ̂1 roughly doubles (factor ≈ 2), because the estimate is a linear function of the data, so its error scales linearly with noise.

**Result (500 fake datasets each, truth = offset fit, same seed):**

|noise|std of σ̂1|
|-|-|
|noise\_std = 5 mV|0.00703 S/m|
|2 × noise\_std = 10 mV|0.01407 S/m|

Ratio = 2.002. The prediction held. The tiny excess over exactly 2 comes from σ = 1/ρ being slightly nonlinear: the std of ρ̂1 itself has ratio 2.000. I should be honest about one caveat: I used the same random seed for both runs, so the doubled-noise datasets are exactly the first set scaled by 2, which makes the ratio close to exactly 2 by construction. The ratio is therefore a check of linearity and my code more than of sampling variability. Independent seeds would give a ratio of 2 only up to \~±5% from Monte Carlo error with 500 runs. The linear-theory value (σ·√\[(AᵀA)⁻¹]₁₁ · σ1²) is 0.0068 S/m for σ̂1 at the original noise, versus 0.0070 in simulation, consistent within the Monte Carlo error. What I learned: the absolute precision on σ1 (about 0.007 S/m, \~0.8%) scales directly with measurement noise, so halving the noise is the only lever besides adding probes.

## Part E: AI use

I used Claude (an AI assistant) to write the four functions in `week01.py`, the analysis script, and a first draft of this report, and to run the code on my data. One thing it got wrong: its first run of `analysis.py` failed because it pointed at a data file path that didn't exist in the submission folder, so the script was changed to take the data path as a command-line argument. It also accidentally created a stray git repository in the wrong directory, which had to be deleted. I checked that the numbers rerun and that the residual and sklearn results make sense. 

