# Week 01 — Least squares on a two-layer composite bar

Nandini Chaturvedi (250700)

# A. Physics

**A1.** Charge conservation under steady conditions gives ∇ · J = 0. Since the sides are insulated, current flows only along the x-direction, so dJₓ/dx = 0. The cross-sectional area is constant, so J = I/A is the same in both layers.

**A2.** Potential φ and normal current density J are continuous at the interface. The electric field E generally jumps because J = σE. Thus,

E₂/E₁ = σ₁/σ₂.
## C. Fit and explain

**C1. Two-parameter fit (without offset)**

The two-parameter fit gives σ₁ = 1.59807 S/m and σ₂ = 0.24108 S/m. The residual RMS is approximately 31.817 mV. The residual plot shows a systematic pattern, particularly near the right end of the bar, where the residuals become strongly negative. This indicates that the model without an offset does not explain the measured voltage data adequately.

![Residuals without offset](figures/residuals_offset_false.png)

**C2. Three-parameter fit (with offset)**

After including a constant voltage offset, the estimated conductivities are σ₁ = 1.72718 S/m and σ₂ = 0.21657 S/m, with an estimated voltage offset v₀ = -0.12761 V. The residual RMS decreases to approximately 5.422 mV.

![Residuals with offset](figures/residuals_offset_true.png)

The residuals are now much more closely distributed around zero, without the strong downward trend observed in the two-parameter fit. This indicates that including the voltage offset significantly improves the model.

**C3. Comparison of the two models**

The three-parameter model performs better than the two-parameter model. Its residual RMS decreases from approximately 31.817 mV to 5.422 mV. This suggests that the measured data contains a voltage offset that should be included in the model.

**C4. Comparison with LinearRegression**

The results obtained using sklearn LinearRegression agree with the three-parameter least-squares fit because LinearRegression uses an intercept by default. Both methods estimate the same conductivity values and voltage offset (up to numerical precision).

## D. Predict, then check

**D1. Prediction**

Before running the simulations, I predicted that doubling the probe noise would approximately double the spread of the estimated conductivity σ₁.

**D2. Simulation results**

I performed 500 simulations using the original noise level and another 500 simulations using twice the original noise level.

The standard deviation of the estimated conductivity σ₁ was:

- Original noise: 0.017344 S/m
- Doubled noise: 0.035520 S/m

The ratio of the two standard deviations was approximately 2.048.

**D3. Conclusion**

The simulation results support my initial prediction. Doubling the probe noise approximately doubled the spread of the estimated conductivity σ₁. The small deviation from exactly 2 is due to random variation in the simulated datasets.

## E. AI use and hygiene

I used AI tools to understand the least-squares method, clarify the physics concepts, debug Python functions, generate residual plots, and understand the simulation results.

One issue I identified was in the initial Part D simulation: the measured noisy voltages were used as the simulation mean instead of the fitted offset model. I corrected this by generating simulated measurements around the fitted voltage curve.

I reviewed the code and results and used them to understand the methods and interpretations presented in this assignment.
