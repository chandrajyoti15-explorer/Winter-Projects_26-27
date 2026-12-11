# report

# Week 1 Assignment — Least squares on a two-layer composite bar

**ID:** 250861_RDheeksha

## Part A: Physics

### A1. Why is the current density J the same in both layers?

In steady state, charge does not accumulate inside the bar. Conservation of
charge gives ∇·J = 0. In one dimension this becomes dJ/dx = 0, so J is
constant along the bar. Therefore, the current density is the same on both
sides of the interface, even though the conductivity changes.

### A2. Interface conditions at x = d

The voltage φ and current density J are continuous at the interface. The
electric field E generally jumps because J = σE and the conductivity changes.
Using J₁ = J₂ gives

$σ_1E_1$ = $σ_2 E_2$

## Part B: Code

The four required functions are implemented in `week01.py` without changing
their names or signatures:

- `design_matrix`: builds the two resistivity columns and optional constant
voltage-offset column.
- `solve_normal`: solves the normal equations using `np.linalg.solve`.
- `solve_lstsq`: uses `np.linalg.lstsq(A, b, rcond=None)[0]`.
- `fit_bar`: fits resistivities, converts them to conductivities, and returns
`sigma1`, `sigma2`, and `v0`.

## Part C: Fit and explain

The data file gives 25 probe measurements. The parameters are:

| Quantity | Value |
| --- | --- |
| Current density, J = I/A | 10.000000 A/m² |
| Interface position, d | 0.053500 m |
| Bar length, L | 0.100000 m |
| Probe noise standard deviation | 0.005000 V |

### C1. Fit with `offset=False`

The two-parameter fit gives:

| Parameter | Estimate |
| --- | --- |
| σ₁ | 1.22065210 S/m |
| σ₂ | 0.28970501 S/m |
| Residual RMS | 0.03166857 V = 31.669 mV |

Residuals are plotted in [`figures/residuals_offset_false.png`](figures/residuals_offset_false.png).
The dashed vertical line marks x = d.

### C2. Interpretation of the two-parameter residuals

The residuals are not consistent with random measurement noise alone. They
show a systematic negative trend toward the grounded end of the bar. For
example, the residual at the final probe (x = 0.09605 m) is
-67.60 mV, and the most negative residual is
-69.90 mV. The residual RMS is 31.67 mV, whereas
the stated noise standard deviation is only 5.00 mV.
Thus the residual RMS is about 6.33 times the noise level.
This suggests that the model without a voltage offset is missing a constant
voltage contribution.

### C3. Refit with `offset=True`

Adding a constant voltage offset gives:

| Parameter | Estimate |
| --- | --- |
| σ₁ | 1.35285690 S/m |
| σ₂ | 0.27272559 S/m |
| v₀ | -0.07313815 V |
| Residual RMS | 0.00327255 V = 3.273 mV |
| Noise standard deviation | 0.00500000 V = 5.00 mV |

Residuals are plotted in [`figures/residuals_offset_true.png`](figures/residuals_offset_true.png).
After adding the offset, the residual RMS falls to 3.27 mV,
which is below the stated noise standard deviation of 5.00 mV.
The residuals are small and do not show the strong systematic trend seen in
the two-parameter fit. I therefore trust the offset model more: it accounts
for the constant voltage shift and leaves residuals consistent with the
measurement-noise scale.

For `answers.json`, the offset-fit electric fields are

$E_1$ = $J/σ_1$ = 7.39176477;,
$E_2$= $J/σ_2$ = 36.66689344;.

### C4. scikit-learn `LinearRegression()` defaults

Fitting `LinearRegression()` to the two-column design matrix made with
`offset=False` gives:

- intercept = -0.07313815 V
- coefficients = [0.73917648, 3.66668934]

These values agree with the three-parameter offset fit. The reason is that
`LinearRegression()` uses `fit_intercept=True` by default, so it adds a
constant intercept even though the supplied design matrix has only the two
resistivity columns. To prevent this, one would have to set
`fit_intercept=False`.

## Part D: Predict, then check

**Prediction :**
doubling the probe-noise standard deviation should approximately double the
spread of the estimated σ̂₁. In least squares, parameter uncertainty scales
approximately linearly with measurement-noise standard deviation when the
design matrix is unchanged. Since conductivity is the reciprocal of
resistivity, this is an approximation for σ̂₁, but it should be close at this
noise level.

I used the offset fit as the underlying truth and generated 500 simulated
datasets at the original probe positions for each noise level. Each simulated
dataset was refitted with the offset model.

| Probe noise standard deviation | Standard deviation of 500 σ̂₁ estimates |
| --- | --- |
| 0.005000 V | 0.01572437 S/m |
| 0.010000 V | 0.03127654 S/m |

The ratio of the simulated spreads is 1.989. This is very close
to the predicted factor of 2. The simulation therefore supports the
prediction. The simulation used NumPy random seed 42 so that the result can
be reproduced. See [`figures/part_d_sigma1_spread.png`](figures/part_d_sigma1_spread.png).

## Part E: AI use and hygiene

I used ChatGPT to help interpret the assignment and check the four
starter functions. I checked the code against the
starter-file docstrings and reran the calculations on my own `.npz` data. I also used it in making the report more formal.

One thing AI did wrong was it was unable to locate and extract data from the .npz file despite the file being present in my system, which I eventually managed to correct manually.