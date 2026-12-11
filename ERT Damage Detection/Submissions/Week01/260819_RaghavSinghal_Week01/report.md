# Week 1 Assignment: Least Squares on a Two-Layer Composite Bar

**ID:** `260819\_RaghavSinghal`

## Part A: Physics

1. Current density is the same in both layers as $\\nabla \\cdot \\mathbf{J} = 0$, so there is no charge pile-up anywhere and the amount of current entering is equal to the amount of current leaving. As the wire is linear, $\\nabla \\cdot \\mathbf{J} = 0$ implies $J = \\text{constant}$.
2. At the interface, $\\phi$ and $J$ remain continuous while $E$ jumps: $\\frac{E\_2}{E\_1} = \\frac{\\sigma\_1}{\\sigma\_2}$.

## Part C: Fit and Explain

### C1. Fit Without Offset (`offset=False`)

Fitting the voltage data without a constant offset yields:

* $\\sigma\_1 = 0.5033\\text{ S/m}$ (`0.5032877618 S/m`)
* $\\sigma\_2 = 0.4147\\text{ S/m}$ (`0.4146645081 S/m`)

![C1: Residuals without offset](figures/part\_c1\_residuals.png)

### C2. Residual Analysis (Without Offset)

The residual plot for the  model (`offset=False`) does **not** look like random  noise plot , it shows a clear inverted-V (piecewise-linear) systematic pattern centered on the layer interface at $x = 0.03\\text{ m}$.

* To the left of the boundary ($x < 0.03\\text{ m}$), residuals rise linearly from roughly **$-25\\text{ mV}$** near $x \\approx 0.006\\text{ m}$, cross zero near $x \\approx 0.011\\text{ m}$, and peak around **$+65\\text{ mV}$** at the interface.
* To the right of the boundary ($x > 0.03\\text{ m}$), residuals drop linearly across zero near $x \\approx 0.05\\text{ m}$ down to roughly **$-131\\text{ mV}$** near $x \\approx 0.095\\text{ m}$.
* **Minimum residual:** `-130.768805325451 mV`
* **Maximum residual:** `65.22518299009982 mV`
* **Residual RMS:** `61.428479826668884  mV`
* **Known `noise\_std`:** `5 mV`

Because the residuals span nearly $196\\text{ mV}$ peak-to-peak and the residual RMS is much larger than `noise\_std`, the 2-parameter model is not suitable.

### C3. Fit With Offset (`offset=True`)

Adding a constant voltage offset $v\_0$ to the model yields:

* $\\sigma\_1 = 0.6125\\text{ S/m}$ (`0.6125177163 S/m`)
* $\\sigma\_2 = 0.3693\\text{ S/m}$ (`0.369293916 S/m`)
* $v\_0 = -0.1399\\text{ V}$ (`-0.1399261268 V`, or $-139.93\\text{ mV}$)
* **Residual RMS:** `0.004960 V` ($4.960\\text{ mV}$)

*(Derived electric fields from the offset fit: $E\_1 = J/\\sigma\_1 = 16.3261\\text{ V/m}$ and $E\_2 = J/\\sigma\_2 = 27.0787\\text{ V/m}$.)*

![C3: Residuals with offset](figures/part\_c3\_residuals.png)

**Comparison with `noise\_std` and Model Choice:**
With the offset included, all residuals fall randomly between roughly **$-7.8\\text{ mV}$** and **$+8.0\\text{ mV}$** around $0\\text{ mV}$ with no trend or kink at $x = 0.03\\text{ m}$. The residual RMS drops to $4.960\\text{ mV}$, which closely matches `noise\_std` (`\[FILL IN noise\_std \* 1000] mV`).

I trust the **3-parameter offset model (`offset=True`)** because the measurements clearly contain a constant reference/contact voltage offset of approximately $-139.93\\text{ mV}$. Omitting $v\_0$ forces the least-squares fit to distort $\\sigma\_1$ and $\\sigma\_2$ to compensate for that shift, whereas including $v\_0$ reduces the residuals down to the expected measurement noise floor.

### C4. Scikit-Learn `LinearRegression()` Comparison

Fitting `LinearRegression()` with its default settings on `design\_matrix(..., offset=False)` produces:

* $\\sigma\_{1,\\text{sklearn}} = 0.6125\\text{ S/m}$ (`0.6125177163 S/m`)
* $\\sigma\_{2,\\text{sklearn}} = 0.3693\\text{ S/m}$ (`0.369293916 S/m`)
* Intercept (`model.intercept\_`): `-0.1399261268 V`

This **agrees with the offset fit (`offset=True`)** (maximum prediction difference $\\approx 0\\text{ V}$). The setting that explains this is **`fit\_intercept=True`**, which is enabled by default in `sklearn.linear\_model.LinearRegression()`. Even though the input design matrix has no column of ones, scikit-learn automatically fits an intercept term ($v\_0$).

## Part D: Predict, Then Check

### Prediction (Committed in `predictions.md`)

When we double the noise in our measurements, the spread (standard deviation) of the measurements is **doubled**. Because the least squares method is linear with respect to noise, doubling the noise doubles the standard deviation and, consequently, the overall spread.

Conductivity ($\\sigma$) is the reciprocal of resistivity, making the relationship nonlinear. However, for small measurements, it exhibits a linear relationship, so the standard deviation of $\\sigma$ will also get almost doubled.

### Simulation Results (500 Monte Carlo Trials)

Using the offset fit as the ground truth (`part\_d.py`):

* **Original noise (`noise\_std`):** `5 mV`
* **Spread of $\\hat{\\sigma}\_1$ (original noise):** `0.006024695619834617 S/m`
* **Spread of $\\hat{\\sigma}\_1$ (doubled noise):** `0.012163835891861654 S/m`
* **Ratio (`spread2 / spread1`):** `2.0189959226845655`

### Comparison and Takeaway

The simulated ratio of `2.0189959226845655` closely matches my prediction of $\\approx 2$. This confirms that at this noise level, the local linear approximation of $\\sigma\_1 = 1/\\rho\_1$ holds very well, so doubling the measurement noise directly doubles the uncertainty in the estimated conductivity. Any slight deviation from an exact factor of $2.0$ is due to finite-sample Monte Carlo variance (500 trials) and the mild nonlinearity of taking the reciprocal $1/\\hat{\\rho}\_1$.

## Part E: AI Use and Hygiene

* **How AI was used:** I used AI for the coding part as I am not so familiar with it and cross checked it myself for any mistakes. Also I used AI to format the report. I provided all the content to AI for creating report and it create the .md file for me. 
* **What I had to change / what it got wrong:** Initially the code gave error in loading of .npz file containing all the data for our model the I have to input the url of the file after that it runs correctly. 

