# Week 1 Assignment Report

## Part A: Physics

### A1
In steady-state conduction with no internal sources or sinks, charge conservation gives $\nabla \cdot \mathbf{J} = 0$. Since the sides of the bar are insulated, current flows strictly along the $x$-axis ($\frac{dJ_x}{dx} = 0$), so $J = I/A$ is constant across both layers.

### A2
* **Continuous:** Voltage ($\varphi$) and normal current density ($J$).
* **Jumps:** Electric field ($E$).
* **Ratio:** Since $J = \sigma_1 E_1 = \sigma_2 E_2$:
  $$\frac{E_2}{E_1} = \frac{\sigma_1}{\sigma_2}$$

## Part C: Fit and Explain

### C1. Fit without offset (`offset=False`)
* $\sigma_1 = 1.486292\text{ S/m}$, $\sigma_2 = 0.157297\text{ S/m}$, residual RMS $= 40.571\text{ mV}$ ($0.040571\text{ V}$).
* ![Residuals without offset](figures/residuals_no_offset.png)

### C2. Residual pattern analysis
* **Not random noise:** Shows a tent-shaped systematic trend from $-18.50\text{ mV}$ (near $x = 0.0063\text{ m}$) up to $+34.70\text{ mV}$ at $x = d = 0.0505\text{ m}$, then down to $-90.62\text{ mV}$ (near $x = 0.0926\text{ m}$) because omitting $v_0$ forces the voltage profile to zero at $x = L$.
* **Size vs. `noise_std`:** Residual RMS is $40.57\text{ mV}$, over $8\times$ larger than `noise_std` ($5.00\text{ mV}$ / $0.005\text{ V}$).

### C3. Refit with offset (`offset=True`)
* $\sigma_1 = 1.773787\text{ S/m}$, $\sigma_2 = 0.150728\text{ S/m}$, $v_0 = -0.109778\text{ V}$ ($-109.78\text{ mV}$), residual RMS $= 4.649\text{ mV}$ ($0.004649\text{ V}$).
* ![Residuals with offset](figures/residuals_with_offset.png)
* Residuals scatter randomly around $0\text{ mV}$ (between $-8.45\text{ mV}$ and $+7.57\text{ mV}$) with RMS ($4.65\text{ mV}$) closely matching `noise_std` ($5.00\text{ mV}$).
* **Trusted model:** **Offset model (`offset=True`)**, because it removes the systematic DC offset bias and leaves only sensor noise.

### C4. `scikit-learn` comparison & electric fields
* `LinearRegression()` (default settings) matches **`offset=True`** ($\sigma_1 = 1.773787\text{ S/m}$, $\sigma_2 = 0.150728\text{ S/m}$, intercept $= -0.109778\text{ V}$) because `fit_intercept=True` is default.
* From the offset fit: $E_1 = 5.637654\text{ V/m}$, $E_2 = 66.344593\text{ V/m}$.

## Part D: Predict, Then Check

* **Prediction:** Doubling the probe noise will **double** the standard deviation of $\hat{\sigma}_1$ (factor of $2.0$), because linear least-squares parameter uncertainty scales linearly with $\sigma_{\text{noise}}$.
* **Simulation results (500 trials on `250536_KhushiGodara` offset fit):**
  * Standard deviation of $\hat{\sigma}_1$ at `1x` noise (`noise_std` $= 0.005\text{ V}$): **$0.032872\text{ S/m}$**
  * Standard deviation of $\hat{\sigma}_1$ at `2x` noise ($0.010\text{ V}$): **$0.066593\text{ S/m}$**
  * Observed ratio (`2x / 1x`): **$2.0258$**
* **Comparison & takeaway:** The simulated ratio ($2.0258$) matches the predicted factor of $2$ within ~1.3%. The slight increase above $2.0$ comes from finite-sample variance across 500 Monte Carlo trials and the mild nonlinearity of taking the reciprocal $\hat{\sigma}_1 = 1/\hat{\rho}_1$ at larger noise levels.

## Part E: AI Use
* **How I used AI:** I used an AI assistant to explain the physics concepts in plain language, structure the functions in `week01.py`, set up the least-squares fitting and Monte Carlo simulation code, and format `predictions.md` and `report.md`.
* **What I had to verify/change:** I checked my `.npz` file keys (`x` and `v` in lowercase) and verified the exact function names, signatures, and dictionary return format (`sigma1`, `sigma2`, `v0`) in `week01.py`.