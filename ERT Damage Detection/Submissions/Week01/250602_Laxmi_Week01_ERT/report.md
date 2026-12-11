# Week 1 report – least squares on a two-layer bar (250602_Laxmi)

Data: d = 0.0336 m, L = 0.1 m, A = 1e-4 m², I = 2 mA (so J = I/A = 20 A/m²), noise_std = 5 mV, 25 probes.

## Part A – Physics

**A1.** In steady state no charge builds up anywhere, so ∇·J = 0. The sides are insulated, so current flows only
along x and this becomes dJ/dx = 0, i.e. J is constant along the whole bar, including across the interface at
x = d. Nothing can pile up at the interface, so the same current I flows through the same area A in both layers:
J = I/A.

**A2.** φ and J are continuous at x = d; E jumps. (If φ jumped, E would be infinite there; J is continuous
because of A1.) Since J = σE, we need σ1·E1 = σ2·E2, so

E2 / E1 = σ1 / σ2.

## Part C – Fit and explain

### C1 (offset = False)
σ1 = **1.084 S/m**, σ2 = **0.2987 S/m**

![residuals, no offset](figures/resid_2param.png)

### C2 – what the residuals look like
Not random. The residuals form a smooth V shape: they fall from about +24 mV at x ≈ 0.003 m to a minimum of
−70.5 mV at x ≈ 0.041 m (just right of the interface d = 0.0336 m), then climb steadily to +102.7 mV at the far end
x ≈ 0.095 m. The mean residual is −1.9 mV for the 7 probes left of d and +29.6 mV for the 18 probes right of d, and
there are only 2 sign changes along x (random noise would flip sign about every other point). The residual RMS is
49.3 mV, about 10× the noise_std of 5 mV. So the model is missing something systematic, not just noisy.

### C3 (offset = True)
σ1 = **0.8892 S/m**, σ2 = **0.3134 S/m**, v0 = **0.1163 V**, residual RMS = **4.12 mV** (noise_std = 5.0 mV)

![residuals, with offset](figures/resid_3param.png)

With the constant v0 the pattern is gone: residuals scatter between −7.4 mV and +11.4 mV with no trend and no kink at
d, and the RMS (4.12 mV) is about the noise level (ratio 0.82; a bit below 1 is expected because 3 parameters were fitted
to 25 points). v0 = 116 mV is more than 20× the noise, so it is clearly real, e.g. a constant bias in the readings.
The offset changes the answer a lot: σ1 drops from 1.084 to 0.889 S/m (the no-offset value is about 22 % too high) and σ2
goes from 0.2987 to 0.3134 S/m. I trust the offset model because it explains the data down to the noise level and leaves
no pattern; the no-offset model gives biased σ's.

### C4 – scikit-learn
Default `LinearRegression()` has `fit_intercept=True`, so it adds its own constant term. On the 2-column design matrix
it gives σ1 = 0.8892, σ2 = 0.3134 and intercept_ = 0.1163 V, i.e. it agrees with my **offset = True** fit.
With `fit_intercept=False` it gives σ1 = 1.084, σ2 = 0.2987, which is my offset = False fit.

E1 = J/σ1 = **22.49 V/m**, E2 = J/σ2 = **63.82 V/m** (offset fit). E2/E1 = 2.837 = σ1/σ2, as A2 says.

## Part D – Predict, then check
My prediction (committed first in predictions.md): std(σ̂1) roughly doubles.

| noise | std of σ̂1 over 500 fits |
|---|---|
| noise_std (5 mV) | <fill after running `python analysis.py <npz> --partd`> |
| 2 × noise_std (10 mV) | <fill> |

Ratio = <fill>. <Say honestly how it compares with your prediction. With only 500 fake datasets the std estimate itself
has about 3 % error, so the ratio can wobble a few percent around 2. Mention that, and the slight nonlinearity of σ = 1/ρ,
if relevant.>

## Part E – AI use
<Write in your own words: what you used AI for (e.g. code skeleton, checking the physics, explaining the sklearn
intercept) and ONE thing it got wrong or you had to change. A real example: the first version of the code guessed the
function names and argument order, and I had to change them to match the week01.py template.>
