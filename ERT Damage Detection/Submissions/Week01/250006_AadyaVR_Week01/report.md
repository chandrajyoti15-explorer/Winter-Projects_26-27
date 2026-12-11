# Week 01 — Least Squares on a Two-Layer Composite Bar

## A. Physics

### A1. Current density continuity

Under steady-state conditions, charge conservation gives:

`∇ · J = 0`

For one-dimensional current flow along the bar:

`dJ/dx = 0`

Therefore, current density is constant along the bar. Since the cross-sectional area is constant, the same current passes through both conducting layers.

`J1 = J2 = J = I/A`

For my dataset, the current density is:

`J = 20.0 A/m²`

### A2. Continuity and Jump at x = d

- **Continuous across x = d:** Voltage φ(x) and current density J are continuous at the interface between the two layers.

  The voltage formula is:

  `φ(x) = Jρ1 max(d − x, 0) + Jρ2 [L − max(x, d)]`

  - **For x < d:**

    `lim(x→d−) φ(x) = Jρ1(d − d) + Jρ2(L − d)`

    `= Jρ2(L − d)`

  - **For x > d:**

    `lim(x→d+) φ(x) = Jρ1(0) + Jρ2(L − d)`

    `= Jρ2(L − d)`

  - **At x = d:**

    `φ(d) = Jρ2(L − d)`

    Both left-hand and right-hand limits are equal to φ(d). Hence, the voltage φ(x) is continuous at x = d.

- **Jump across x = d:** The electric field E(x) jumps at the interface because conductivity changes from σ1 to σ2, while current density J stays constant.

- **Ratio E2/E1:** Using `E = J/σ` (from `J = σE`),

  `E2/E1 = (J/σ2)/(J/σ1) = σ1/σ2`

## B. Implementation

I implemented the four required functions in `week01.py`.

### B1. design_matrix

This function constructs the design matrix for the two-layer composite bar. The first column represents the contribution from the first layer, and the second column represents the contribution from the second layer. When `offset=True`, a third column containing ones is added to fit a constant voltage offset.

### B2. solve_normal

This function calculates the least-squares solution using the normal equations:

`theta = (A.T @ A)^(-1) @ A.T @ b`

I used `numpy.linalg.solve` to solve the resulting system.

### B3. solve_lstsq

This function calculates the least-squares solution using `numpy.linalg.lstsq` with `rcond=None`. This method is generally more numerically stable than explicitly solving the normal equations.

### B4. fit_bar

This function calculates current density from current and area, constructs the design matrix, and obtains the fitted parameters.

The fitted resistivities are converted into conductivities using:

`sigma1 = 1/rho1`

`sigma2 = 1/rho2`

It also returns the fitted voltage offset when the offset is included.



## C. Fit and explain

The current density and measurement noise standard deviation from my dataset are:

- Current density: J = 20.0 A/m²
- Noise standard deviation: noise_std = 0.005 V = 5 mV

### C1. Two-parameter fit (offset=False)

First, I fitted the measured voltage data using the two-parameter model without a constant voltage offset.

The fitted conductivities were:

- sigma1 = 1.5668939146 S/m
- sigma2 = 0.0711765974 S/m

The residuals were calculated as:

`residual = measured voltage - predicted voltage`

I plotted the residuals against probe position x in millivolts (mV), with a vertical line at x = d to indicate the interface between the two layers.

The residual plot is saved as:

`figures/residuals_2param.png`
<img width="2328" height="1407" alt="residuals_2param" src="https://github.com/user-attachments/assets/ecb94e38-596e-453c-bcab-2901d7868f5b" />


### C2. Analysis of two-parameter residuals

The residual RMS for the two-parameter fit was:

`Residual RMS = 0.0493102840 V = 49.3103 mV`

The measurement noise standard deviation was:

`noise_std = 0.005 V = 5 mV`

Therefore, the residual RMS is approximately 9.86 times larger than the measurement noise standard deviation.

The residuals show a clear systematic pattern rather than random scatter around zero.

The residual statistics are:

- Mean residual in layer 1 (x < d): +15.1425 mV.
- Mean residual in layer 2 (x > d): -40.5008 mV.
- Maximum residual: +37.2868 mV.
- Minimum residual: -92.3640 mV.

In particular, the residuals become strongly negative towards the end of the second layer. This indicates that the two-parameter model is missing an important contribution, such as a constant voltage offset.

Therefore, the two-parameter model does not describe the measured data sufficiently well.

### C3. Three-parameter fit (offset=True)

Next, I refitted the data using the three-parameter model, which includes a constant voltage offset v0 added to every reading.

The fitted parameters were:

- sigma1 = 1.7141359040 S/m
- sigma2 = 0.0702294700 S/m
- v0 = -0.1324104754 V

The residual RMS was:

`Residual RMS = 0.0039839227 V = 3.9839 mV`

The measurement noise standard deviation is 5 mV, so the residual RMS is close to the expected measurement noise.

The residual statistics are:

- Mean residual in layer 1 (x < d): -0.2156 mV.
- Mean residual in layer 2 (x > d): +0.1438 mV.
- Maximum residual: +9.6604 mV.
- Minimum residual: -8.4704 mV.

The residuals are now distributed around zero without the strong systematic pattern seen in the two-parameter fit.

The residual plot is saved as:

`figures/residuals_3param.png`

Including the constant voltage offset reduces the residual RMS from 49.3103 mV to 3.9839 mV. This is a substantial improvement. I trust the three-parameter model more because its residuals are much smaller and are consistent in size with the measurement noise.
<img width="2341" height="1407" alt="residuals_3param" src="https://github.com/user-attachments/assets/157efd0f-d875-4511-a293-650e67b8f51d" />


### C4. Comparison with scikit-learn

I fitted the same data using scikit-learn's `LinearRegression()` with its default settings, using the two-column design matrix without an offset column.

The scikit-learn results were:

- sigma1 = 1.7141359040 S/m
- sigma2 = 0.0702294700 S/m
- Intercept = -0.1324104754 V

These results agree with my three-parameter fit rather than the two-parameter fit.

The reason is that scikit-learn's `LinearRegression()` uses `fit_intercept=True` by default. This setting automatically fits a constant intercept even though the design matrix contains only two columns.

This is equivalent to adding a column of ones to the design matrix and fitting a constant voltage offset. Therefore, scikit-learn produces results equivalent to my three-parameter fit.

### Electric field calculations

Using the three-parameter fit, the electric field in each layer is calculated using:

`E1 = J/sigma1`

`E2 = J/sigma2`

For the first layer:

`E1 = 20.0/1.7141359040`

`E1 = 11.6676862977 V/m`

For the second layer:

`E2 = 20.0/0.0702294700`

`E2 = 284.7807337777 V/m`

Therefore, the final electric field values are:

- E1 = 11.6676862977 V/m
- E2 = 284.7807337777 V/m

The electric field is much larger in the second layer because its conductivity is lower.

## D. Predict, then check

I predicted that doubling the measurement noise would approximately double the spread in the estimated conductivity sigma1.

I tested this using 500 simulated datasets at each noise level, using the three-parameter fit. The fitted three-parameter model was used as the underlying model, and independent Gaussian noise was added to generate the simulated datasets.

The results were:

| Probe noise standard deviation | Estimated sigma1 spread (S/m) |
|---|---:|
| 0.005 V | 0.012992 |
| 0.010 V | 0.025862 |

The ratio of the two spreads is approximately:

`0.025862/0.012992 = 1.99`

Therefore, the spread approximately doubled when the measurement noise doubled. This agrees with my prediction and shows that greater measurement noise produces greater uncertainty in the estimated conductivity.

The ratio is close to, but not exactly, two because the simulation uses a finite number of random datasets and conductivity is calculated as the reciprocal of resistivity.

## E. AI use and hygiene

I used ChatGPT to help understand the assignment, clarify the physics and least-squares method, debug my Python implementation, and interpret the numerical results.

I reviewed the suggested code, ran the scripts myself, and checked the numerical outputs against my own dataset. I used AI assistance as a learning aid while completing and checking the work.

## Reproduction

The analysis was performed using Python with NumPy, Matplotlib, and scikit-learn.

The script `analysis.py` loads my assigned dataset, performs the two-parameter and three-parameter fits, generates the residual plots, compares the results with scikit-learn, calculates the electric fields, and runs the Monte Carlo simulation.

The implementation of the required functions is provided in `week01.py`.
