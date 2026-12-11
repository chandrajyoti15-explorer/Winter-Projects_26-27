# Week 1: Least Squares on a Two-Layer Composite Bar

**Student / ID:** Jenil Patel (`250487_JenilPatel`) 

---

## Part A: Physics

### A1. Current Density Uniformity ($\nabla \cdot \mathbf{J} = 0$)
When we conserve charge in steady state, we get $\nabla \cdot \mathbf{J} = 0$. Its given that the lateral sides of the bar are insulated, no current escapes through the boundary, so 1D current flow along $x$ satisfying $\frac{dJ_x}{dx} = 0$. Integrating this we get J = constant along x axis, hence we can say that current density is same in both the regions.

### A2. Continuity and Jump at $x = d$
* **Continuous across $x = d$:** Voltage $\phi(x)$ and current density $J$.
  We have the formula $\phi(x) = J\rho_1 \max(d - x, 0) + J\rho_2\bigl(L - \max(x, d)\bigr)$ :
  * For $x < d$: $\lim_{x \to d^-} \phi(x) = J\rho_1(d - d) + J\rho_2(L - d) = J\rho_2(L - d)$
  * For $x > d$: $\lim_{x \to d^+} \phi(x) = J\rho_1(0) + J\rho_2(L - d) = J\rho_2(L - d)$
  * At $x = d$: $\phi(d) = J\rho_2(L - d)$,
  $\lim_{x \to d^-} \phi(x) = \lim_{x \to d^+}, \phi(x) = \phi(d)$ .Hence $\phi(x)$ is continuous at $x = d$ .
* **Jumps across $x = d$:** Electric field $E(x)$ jumps at $x = d$ because conductivity changes from $\sigma_1$ to $\sigma_2$ while $J$ stays constant.
* **Ratio $E_2 / E_1$:** Using $E = J/\sigma$ (from $\mathbf{J} = \sigma \mathbf{E}$),
  $$\frac{E_2}{E_1} = \frac{J/\sigma_2}{J/\sigma_1} = \frac{\sigma_1}{\sigma_2}$$


---
## Experimental Parameters

- Bar length: $L = 0.1\text{ m}$
- Segment interface: $d = 0.0646\text{ m}$ (bar grounded at $x = L$)
- Cross-sectional area: $A = 10^{-4}\text{ m}^2$
- Applied current: $I = 0.002\text{ A}$
- Current density: $J = \dfrac{I}{A} = 20\text{ A/m}^2$
- Known probe noise standard deviation: $\sigma_{\text{noise}} = 0.005\text{ V}$ ($5.0000\text{ mV}$)

---

## Part C: Least-Squares Fitting and Residual Analysis

### C1. Fit Without Offset (`offset=False`)

Using the 2-column design matrix $\big[J\max(d - x, 0),\ J(L - \max(x, d))\big]$ with `offset=False`, least-squares estimation gives:

- $\hat{\sigma}_1 = 0.94316201\text{ S/m}$
- $\hat{\sigma}_2 = 0.32027529\text{ S/m}$
- Residual RMS: $0.019691741\text{ V}$ ($19.6917\text{ mV}$)
- Residual range: $[-27.8774\text{ mV},\ 63.5178\text{ mV}]$

![Residuals for offset=False](figures/residuals_offset_false.png)

---

### C2. Residual Analysis (`offset=False`)

Inspecting the residual plot $r_i = v_i - \hat{v}_i$ against position $x$ with a vertical dashed line at $x = d = 0.0646\text{ m}$:

- There is a clear systematic trend across the two layers rather than random noise: in layer 1 ($x < d$), residuals start near $+1.96\text{ mV}$ at $x = 0.0056\text{ m}$ and drift steadily downward to $-27.88\text{ mV}$ at $x = 0.0550\text{ m}$ ($-18.28\text{ mV}$ at $x = 0.0633\text{ m}$), then jump past the interface $x = d$ into positive values in layer 2 ($+19.95\text{ mV}$ at $x = 0.0762\text{ m}$ climbing to $+63.52\text{ mV}$ at $x = 0.0868\text{ m}$).
- The residual RMS is $19.6917\text{ mV}$ ($0.01969\text{ V}$), nearly $4\times$ larger than $\sigma_{\text{noise}} = 5.0000\text{ mV}$ ($0.005\text{ V}$), because forcing the voltage to $0$ at $x = L$ omits a constant voltage offset in the measurements.

---

### C3. Refit With Offset (`offset=True`)

Including the constant offset column (`offset=True`) gives:

- $\hat{\sigma}_1 = 0.92129416\text{ S/m}$
- $\hat{\sigma}_2 = 0.33990593\text{ S/m}$
- $\hat{v}_0 = 0.10737592\text{ V}$ ($107.3759\text{ mV}$)
- Residual RMS: $0.0051895953\text{ V}$ ($5.1896\text{ mV}$)
- Residual range: $[-12.4054\text{ mV},\ 6.9338\text{ mV}]$

![Residuals for offset=True](figures/residuals_offset_true.png)

**Model Selection:**
- The `offset=True` residual RMS of $0.0051895953\text{ V}$ ($5.1896\text{ mV}$) matches the known probe noise $\sigma_{\text{noise}} = 0.005\text{ V}$ ($5.0000\text{ mV}$), and the residuals scatter randomly around $0\text{ mV}$ across $x = d = 0.0646\text{ m}$ without any layer-dependent drift or jump at the interface.
- Therefore, **`offset=True`** is the trustworthy model because $\hat{v}_0 \approx 0.1074\text{ V}$ captures the constant baseline offset and leaves only measurement noise in the residuals.

---

### C4. Cross-Check With `scikit-learn` `LinearRegression()`

Fitting `LinearRegression()` with default settings on `design_matrix(x, d, L, J, offset=False)` matches **`offset=True`**:

- **Default (`fit_intercept=True`):** `coef_ = [1.0854297, 2.9419905]`, `intercept_ = 0.10737592`
- **`fit_intercept=False`:** `coef_ = [1.0602632, 3.1223139]`, `intercept_ = 0`

Because `LinearRegression()` defaults to `fit_intercept=True`, it automatically fits an intercept term ($\hat{v}_0 = 0.10737592\text{ V}$) alongside $\hat{\rho}_1$ and $\hat{\rho}_2$, agreeing with the 3-parameter `offset=True` fit.

---

## Derived Electric Fields (From `offset=True` Fit)

Using $E_k = J / \hat{\sigma}_k$ with $J = 20\text{ A/m}^2$:

- $E_1 = \dfrac{20}{0.92129416} = 21.708593\text{ V/m}$
- $E_2 = \dfrac{20}{0.33990593} = 58.839809\text{ V/m}$

---
## Part D: Monte Carlo Noise Sensitivity (500 Trials)

Simulating $500$ noisy realizations around the `offset=True` fit at $\sigma = 0.005\text{ V}$ (`1x` noise) and $\sigma = 0.01\text{ V}$ (`2x` noise) yields:

- **`1x` noise ($\sigma = 0.005\text{ V}$, $500$ trials):** $\text{mean}(\hat{\sigma}_1) = 0.9212518\text{ S/m}$, $\text{std}(\hat{\sigma}_1) = 0.0028297538\text{ S/m}$
- **`2x` noise ($\sigma = 0.01\text{ V}$, $500$ trials):** $\text{mean}(\hat{\sigma}_1) = 0.92105259\text{ S/m}$, $\text{std}(\hat{\sigma}_1) = 0.0056557511\text{ S/m}$
- **Standard deviation scaling ratio (`2x / 1x`):** $1.9987$

**Interpretation:**
- The sample mean of $\hat{\sigma}_1$ stays centered around $\approx 0.921\text{ S/m}$ across both noise levels, showing no significant bias from zero-mean Gaussian probe noise.
- Doubling the probe noise standard deviation from $0.005\text{ V}$ to $0.01\text{ V}$ increases $\text{std}(\hat{\sigma}_1)$ by a factor of $1.9987 \approx 2.0$, matching the theoretical linear scaling of least-squares estimators with additive noise amplitude. The ratio differs slightly from $2.0000$ because $500$ trials is a finite Monte Carlo sample (with independent random noise draws at each noise level, so sample standard deviations carry finite-sample variance rather than equaling the exact $N \to \infty$ limit).

## Part E: AI Use and Hygiene

* **How AI tools were used:** I used AI for preparing this report as I was not that much familiar with writing mathematical equations in a .md file. Furthermore I used it to get the syntax and understanding how to extract the data from .npz file. I was able to write the functions and do the maths myself however for part c, generating graph syntax I used AI. For script writing as it was mentioned that it should give output of my data, I had to use AI to combine the three functions such that they work together else I while working on the project initially, used the code for part D on terminal and also had taken the data on a seperate file and then worked.
* **What AI got wrong or what you had to change:** For extracting data from the npz file, it was not able to properly locate the file, I had to find out the error in its syntax. When I used AI for running my data and week01 functions, itt made some changes on it own and took the ground as x=0 rather than x=L, I figured that out bcz in that case I was getting negative values of sigma 1 and sigma 2, also the values were diff when I manually put the data in the week01 functions.
