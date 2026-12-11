# Week 01 Report: Two-Layer Bar Least Squares

## Part A: Physics of the Two-Layer Bar

- **A1 (Uniform current density):** In steady state, charge conservation gives $\nabla \cdot \mathbf{J} = 0$. For a uniform cross-sectional bar with no current sources or sinks along the interior, the axial current density reduces to $\frac{dJ}{dx} = 0$, so $J = I/A = 10.0\text{ A/m}^2$ is constant along the bar.

- **A2 (Interface conditions at $x = d$):** Across the material interface at $x = d = 0.0603\text{ m}$, the electric potential $\varphi$ is continuous (no infinite electric field/surface charge dipole sheet) and the axial current density $J$ is continuous from $\nabla \cdot \mathbf{J} = 0$. The electric field $E_x = -\frac{d\varphi}{dx} = \frac{J}{\sigma}$ **jumps** across the interface because conductivity $\sigma$ changes from $\sigma_1$ to $\sigma_2$. Since $J = \sigma_1 E_1 = \sigma_2 E_2$, the electric field ratio is:
  $$\frac{E_2}{E_1} = \frac{\sigma_1}{\sigma_2}$$

## Part C: Data Fitting and Residual Analysis

Using dataset `250279_DharmiBhimani.npz` ($d = 0.0603\text{ m}$, $L = 0.1\text{ m}$, $\text{area} = 10^{-4}\text{ m}^2$, $\text{current} = 10^{-3}\text{ A}$, $\text{noise\_std} = 0.005\text{ V}$):

- **Without offset (`offset=False`, 2 parameters):** $\hat{\sigma}_1 \approx 1.4227\text{ S/m}$, $\hat{\sigma}_2 \approx 0.2701\text{ S/m}$, residual RMS $= 0.02705\text{ V}$ ($\approx 27.05\text{ mV}$), with residuals ranging from about $-68.98\text{ mV}$ to $+15.35\text{ mV}$. In `figures/residuals_no_offset.png`, the residuals show a clear systematic trend rather than zero-mean random noise around the interface $x = d$.
- **With offset (`offset=True`, 3 parameters):** $\hat{\sigma}_1 \approx 1.4856\text{ S/m}$, $\hat{\sigma}_2 \approx 0.2557\text{ S/m}$, $\hat{v}_0 \approx -0.07336\text{ V}$, and residual RMS $= 0.00479\text{ V}$ ($\approx 4.79\text{ mV}$), closely matching `noise_std = 0.005 V` ($5\text{ mV}$). In `figures/residuals_with_offset.png`, residuals scatter nearly symmetrically around $0\text{ mV}$ (about $-7.18\text{ mV}$ to $+8.89\text{ mV}$) across both sides of the dashed line at $x = d$.
- **Scikit-learn comparison:** Calling `LinearRegression()` with default arguments on the 2-column matrix (`offset=False`) returns `intercept_ ≈ -0.07336 V` and slopes matching the 3-parameter fit because `fit_intercept=True` by default, automatically adding a constant offset column. From the 3-parameter fit, $E_1 = J/\hat{\sigma}_1 \approx 6.7315\text{ V/m}$ and $E_2 = J/\hat{\sigma}_2 \approx 39.1122\text{ V/m}$.

## Part D: Noise Scaling and Monte Carlo Simulation

- **Prediction (`predictions.md`):** Predicted that doubling probe noise from $0.005\text{ V}$ to $0.01\text{ V}$ would roughly double ($\sim 2\times$) the spread of $\hat{\sigma}_1$.
- **500-trial simulation results:**
  - At `noise_std = 0.005 V`: mean $\hat{\sigma}_1 = 1.485038\text{ S/m}$, sample std $= 0.016418\text{ S/m}$.
  - At `2 * noise_std = 0.01 V`: mean $\hat{\sigma}_1 = 1.487117\text{ S/m}$, sample std $= 0.031999\text{ S/m}$.
  - Ratio $\text{std}(2\times) / \text{std}(1\times) = 1.9490$, closely matching the $\sim 2\times$ prediction.

## AI Use

- **How AI tools were used:** I used AI assistance to troubleshoot running Python on macOS. I was not familiar to extract `.npz` file so I took help form AI to get that. I was also unfamiliar in writing reports including symbols and mathematical equations (I did not know the syntax of it) so I took help from AI for that. Furhtermore, I used it in writing commands to generate the `.png` files for the graphs and save it under the folder `figures`.
- **What I had to adjust / got wrong:** Some of the initial code examples used uppercase keys (`'X'` and `'V'`) and a plain `python` command, which did not work directly on my setup. I checked my actual `.npz` file keys (`'x'` and `'v'`), installed the required libraries explicitly and verified the file paths and commit order (`predictions.md` before running the Part D simulation) myself.I had to verify that `fit_bar` returned the exact dictionary keys (`sigma1, sigma2, and v0`) with `v0 = 0.0` `when offset=False`.
