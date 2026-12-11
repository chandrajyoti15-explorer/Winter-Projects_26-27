# Week 1 Report — Least Squares on a Two-Layer Composite Bar

**ID:** `251117_TanmayBardia`  
**Data file:** `Assignments/Week01/data/251117_TanmayBardia.npz`  
**Parameters in data:** $n = 25$ probes, $d = 0.053\text{ m}$, $L = 0.1\text{ m}$, $A = 10^{-4}\text{ m}^2$, $I = 10^{-3}\text{ A}$ ($J = I/A = 10.0\text{ A/m}^2$), `noise_std` $= 0.005\text{ V}$ ($5.00\text{ mV}$).

---

## Part A: Physics

### A1. Why is the current density $J$ the same in both layers?
In steady state, charge does not pile up inside the bar, so the continuity equation gives $\nabla \cdot \mathbf{J} = 0$. Because the sides of the bar are insulated, current flows along the $x$-direction ($\mathbf{J} = J(x)\,\hat{\mathbf{x}}$), which gives $\frac{dJ}{dx} = 0$. Hence $J$ is constant throughout both layers $= I/A$.

### A2. Continuity and jump conditions at $x = d$
- **Continuous:** the electric potential $\varphi$ (a jump in $\varphi$ will need infinite electric field $E = -d\varphi/dx$) and the normal current density $J$ (since charge cannot pile up at the boundary, $J_1 = J_2$).
- **Jumps:** the electric field $E$.
  $$\frac{E_2}{E_1} = \frac{\sigma_1}{\sigma_2}.$$

---

## Part C: Fit and Explain

### C1. Two-parameter fit (`offset=False`)
- $\sigma_1 = 1.067311\text{ S/m}$, $\sigma_2 = 0.097838\text{ S/m}$

![2-parameter residuals](figures/residuals_2param.png)

![Voltage fits](figures/voltage_fit.png)

### C2. Reading the 2-parameter residual plot
The residuals show a clear V-shaped pattern rather than random noise:
- For $x < d$ ($0.053\text{ m}$), residuals drop from $+8.45\text{ mV}$ ($x = 0.00675\text{ m}$) to $-24.87\text{ mV}$ at $x = 0.05303\text{ m}$.
- For $x > d$, they rise steeply to $+68.72\text{ mV}$ at $x = 0.09385\text{ m}$.
- **Vs. `noise_std`:** The residual RMS ($26.16\text{ mV}$) is over $5\times$ `noise_std` ($5.00\text{ mV}$), indicating a missing constant voltage offset.

### C3. Three-parameter fit (`offset=True`)
- $\sigma_1 = 1.026291\text{ S/m}$, $\sigma_2 = 0.099789\text{ S/m}$, $v_0 = 0.080719\text{ V}$
- Residual RMS $= 4.30\text{ mV}$
- Electric fields: $E_1 = J / \sigma_1 = 9.743823\text{ V/m}$, $E_2 = J / \sigma_2 = 100.211195\text{ V/m}$

![3-parameter residuals](figures/residuals_3param.png)

- **Vs. `noise_std`:** The RMS ($4.30\text{ mV}$) matches `noise_std` ($5.00\text{ mV}$), and residuals scatter randomly between $-11.70\text{ mV}$ and $+6.78\text{ mV}$ with no trend across $x = d$.
- **Trusted model:** The **3-parameter (`offset=True`)** model, because it removes the systematic drift caused by the $80.72\text{ mV}$ offset and leaves only zero-mean probe noise.

### C4. `sklearn.linear_model.LinearRegression()` check
Fitting `LinearRegression()` with default settings on `design_matrix(..., offset=False)` gives $\sigma_1 = 1.026291\text{ S/m}$, $\sigma_2 = 0.099789\text{ S/m}$, and `intercept_` $= 0.080719\text{ V}$.
- It matches the **3-parameter (`offset=True`)** fit because `LinearRegression()` defaults to `fit_intercept=True`, which automatically adds a constant offset term.

---

## Part D: Predict, Then Check

- **Prediction (committed in `predictions.md`):** The spread of $\hat{\sigma}_1$ would grow by a factor of $2$ (roughly double). Because $\hat{\theta}$ is linear in the noisy voltages $v$, doubling `noise_std` doubles the standard deviation of $\hat{\rho}_1$; since $\sigma_1 = 1/\rho_1$, first-order error propagation gives $\Delta\sigma_1 \approx -\Delta\rho_1 / \rho_1^2$, which stays linear in $\Delta\rho_1$ for small noise.
- **Simulation results (500 trials using the 3-parameter offset fit as truth, $\sigma_1 = 1.026291\text{ S/m}$):**
  - At $1\times$ `noise_std` ($5.00\text{ mV}$): $\text{std}(\hat{\sigma}_1) = 0.007164\text{ S/m}$ (mean $= 1.026033\text{ S/m}$)
  - At $2\times$ `noise_std` ($10.00\text{ mV}$): $\text{std}(\hat{\sigma}_1) = 0.014639\text{ S/m}$ (mean $= 1.026055\text{ S/m}$)
  - **Ratio (`2x / 1x`):** $2.0436$

![Part D sigma1 spread](figures/partd_sigma1_spread.png)

- **What I learned from the difference:** The observed ratio ($2.0436$) agrees closely with the predicted factor of $2$ (about $2.2\%$ higher). Because the relative error in $\hat{\sigma}_1$ is small ($\approx 0.7\%$ at $1\times$ and $\approx 1.4\%$ at $2\times$), the linear approximation $\Delta\sigma_1 \approx -\Delta\rho_1/\rho_1^2$ works well; the slight excess above $2.0$ is expected from finite-sample Monte Carlo randomness across $500$ trials (along with a tiny nonlinearity from $1/\hat{\rho}_1$ curving upward at larger fluctuations).

---

## Part E: AI Use and Hygiene

- **How AI was used:** I used Gemini to create this report as i did not know how to make a proper md file, Used AI to understand the part D and generated syntax for it, Used Ai for adding spans in graph to better understand results.
- **What went wrong / had to be fixed:** couldnt install scikit natively :( had to use venv and figuring out part D.
