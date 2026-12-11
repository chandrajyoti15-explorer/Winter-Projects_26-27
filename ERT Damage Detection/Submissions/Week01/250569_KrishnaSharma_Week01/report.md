# Week 1 Report — Least Squares on a Two-Layer Composite Bar

**Name:** Krishna Sharma  
**Roll number:** 250569

## Part A — Physics

### A1. Why is current density the same in both layers?

For steady current, charge does not build up at the interface. Charge conservation gives ∇·J = 0. In this one-dimensional bar, this means the current density along x is constant, so the same J passes through both layers.

### A2. What is continuous at x = d?

The voltage φ is continuous, and the normal component of current density J is continuous. The electric field E generally jumps because E = J/σ and the conductivity changes at the interface. Therefore,

E₂/E₁ = (J/σ₂)/(J/σ₁) = σ₁/σ₂.

## Part C — Fit and explain

The current density for this dataset is J = I/A = 10 A/m².

### C1. Fit with offset=False

The two-parameter fit gives:

- σ₁ = 1.135873535 S/m
- σ₂ = 0.270954954 S/m

Residual plot: [Two-parameter residuals](figures/residuals_2param.png).

### C2. Inspect the two-parameter residuals

The residuals are not just a small random cloud around zero. They become strongly positive near the end of the bar: at x = 0.07515 m the residual is 32.59 mV, and at x = 0.09736 m it is 81.85 mV. The last value is about 16.4 times the stated noise standard deviation (5.0 mV). This visible trend suggests that the model without a constant voltage offset is missing something.

### C3. Refit with offset=True

The three-parameter fit gives:

- σ₁ = 1.112835715 S/m
- σ₂ = 0.287155582 S/m
- v₀ = 0.086480102 V
- Residual RMS = 0.004506597 V = 4.507 mV`
## Part D — Predict, then check

The prediction was written in `predictions.md` and was committed before writing or running the code.

**Prediction:** If the noise standard deviation doubles, the spread of σ̂₁ should approximately double.

**Simulation results:** 

- Standard deviation of σ̂₁ at the original noise level: **0.00805038731 S/m**
- Standard deviation of σ̂₁ at twice the noise level: **0.016334927 S/m**
- Comparison with prediction and what I learned: Doubling the probe noise increased the standard deviation of σ̂₁ by a factor of about <ratio = 2x_std / 1x_std>, which matches my prediction that the spread would roughly double. I learned that while least-squares resistivity estimates scale strictly linearly with voltage noise, converting back via σ̂₁ = 1/ρ̂₁ introduces slight non-linearity (and skewness at larger noise), alongside minor finite-sample variation across 500 trials.

## Part E — AI use and hygiene

AI tools were used to help understand the least-squares model, clarify the assignment requirements, and review the Python implementation. I checked the calculations against my own dataset and the assignment's model equations.

**One thing I had to verify or correct while using AI:** I verified from Lecture 1 that the least-squares model is linear in resistivity (ρ), not directly in conductivity (σ). Therefore, we first calculate the resistivities using least squares and then convert them into conductivities using σ = 1/ρ. This helped me understand why the code estimates resistivity first instead of conductivity.
