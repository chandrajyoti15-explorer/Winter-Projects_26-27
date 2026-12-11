# Week 1 Assignment: Least Squares on a Two-Layer Composite Bar

Name: Geddam Karthikeya Ram Rishit  
Roll. no. 260405

## Part A: Physics

**A1.** In steady state with no internal charge sources or sinks, charge conservation requires $\nabla \cdot \mathbf{J} = 0$. Because the lateral sides of the bar are insulated, current flows strictly along the $x$-axis ($J_y = J_z = 0$), reducing the divergence equation to $\frac{\partial J_x}{\partial x} = 0$. Consequently, the current density $J_x = J = I/A$ is constant across both layers.

**A2.** At the interface $x = d$, the electrostatic potential $\varphi$ and the normal current density $J$ are continuous (since no surface charge accumulates in steady state), whereas the electric field $E = J/\sigma$ jumps discontinuously due to the change in conductivity. Equating the normal current densities $J_1 = J_2$ gives $\sigma_1 E_1 = \sigma_2 E_2$, so:
$$\frac{E_2}{E_1} = \frac{\sigma_1}{\sigma_2}$$

---

## Part C: Fit and Explain

**C1. Two-Parameter Fit (`offset=False`)**
* $\sigma_1 = 1.544396\ \text{S/m}$
* $\sigma_2 = 0.054774\ \text{S/m}$

![2-Parameter Fit Residuals](figures/residuals_2param.png)

**C2. Residual Analysis (`offset=False`)**
* The residuals do **not** resemble zero-mean random noise; they show a strong systematic trend across the bar with a noticeable slope change across the interface $x = d = 0.0466\ \text{m}$.
* Numerically, the residuals span from **$-16.98\ \text{mV}$ to $+60.12\ \text{mV}$**, giving a residual RMS of **$24.25\ \text{mV}$**—nearly **$5\times$ larger** than `noise_std` ($5.00\ \text{mV}$).
* Visually, the residuals form a distinct V-shape across the bar: they start near $0$ to $+7\ \text{mV}$ for $x \in [0.011, 0.030]\ \text{m}$, dip negative around the interface $x = d = 0.0466\ \text{m}$ (reaching $-16.98\ \text{mV}$ at $x \approx 0.042\ \text{m}$), and then rise steeply in Layer 2 up to $+60.12\ \text{mV}$ near $x = 0.092\ \text{m}$ because the model forces $\hat{v}(L) = 0$ instead of accounting for the $+71.03\ \text{mV}$ baseline offset.

**C3. Three-Parameter Fit (`offset=True`)**
* $\sigma_1 = 1.472339\ \text{S/m}$
* $\sigma_2 = 0.055016\ \text{S/m}$
* $v_0 = 71.0339\ \text{mV}$ ($0.071034\ \text{V}$)
* Residual RMS = **$5.4577\ \text{mV}$** (spanning $-7.89\ \text{mV}$ to $+16.43\ \text{mV}$)
* Derived electric fields: $E_1 = J/\sigma_1 = 13.583828\ \text{V/m}$ and $E_2 = J/\sigma_2 = 363.531777\ \text{V/m}$ (note $E_2/E_1 = 26.7621 = \sigma_1/\sigma_2$, matching Part A2).

![3-Parameter Fit Residuals](figures/residuals_3param.png)

* **Comparison & Model Choice:** Adding $v_0$ reduces the residual RMS from $24.25\ \text{mV}$ down to **$5.46\ \text{mV}$**, which aligns closely with `noise_std` ($5.00\ \text{mV}$), and eliminates the spatial bias across $x = d$. I trust the **3-parameter model** because it isolates the constant measurement/ground voltage offset ($v_0 \approx 71.03\ \text{mV}$) instead of absorbing it into biased conductivity estimates.

**C4. Scikit-Learn `LinearRegression()` Comparison**
* Fitting `LinearRegression()` with default settings on `design_matrix(..., offset=False)` yields $\sigma_1 = 1.472339\ \text{S/m}$, $\sigma_2 = 0.055016\ \text{S/m}$, and intercept $0.071034\ \text{V}$, which agrees exactly with my **3-parameter (`offset=True`)** fit.
* **Reason:** `LinearRegression` defaults to `fit_intercept=True`, automatically centering the features and fitting an intercept column equivalent to $v_0$.

---

## Part D: Predict, Then Check

* **Prediction (committed prior to simulation):** Doubling the probe noise doubles the standard deviation of $\hat{\sigma}_1$ (a factor of **$2.0$**), since $\text{SD}(\hat{\rho}_1) \propto \sigma_{\text{noise}}$ in linear least squares and first-order error propagation gives $\text{SD}(\hat{\sigma}_1) \approx \sigma_1^2\,\text{SD}(\hat{\rho}_1)$.
* **Monte Carlo Results (500 trials per noise level):**
  * $\text{SD}(\hat{\sigma}_1)$ at $1\times\text{noise\_std}$ ($5.0\ \text{mV}$): **$0.011443\ \text{S/m}$**
  * $\text{SD}(\hat{\sigma}_1)$ at $2\times\text{noise\_std}$ ($10.0\ \text{mV}$): **$0.023180\ \text{S/m}$**
  * Empirical ratio ($2\times / 1\times$): **$2.0258$**
* **Comparison:** The observed ratio of $2.0258$ matches the predicted factor of $2.0$ within $1.3\%$. The small difference comes from finite Monte Carlo sampling noise over 500 trials and minor second-order nonlinearity in the inversion $\hat{\sigma}_1 = 1/\hat{\rho}_1$ at higher noise levels.

---

## Part E: AI Use

* **What I used AI for:** I used an AI assistant to help write the Python code for week01.py, the residual plotting code, and the Monte Carlo simulation in script.py, as well as to format the equations in report.md. After running the code, I went through the logic and cross-checked the output numbers against the physics formulas myself to make sure the results made sense.
* **What I had to change:** The first version of the script used a hardcoded relative path that failed to find 260405_GeddamRishit.npz in my folder setup, so I had to adjust the path handling to work both locally and inside the repository directory. 