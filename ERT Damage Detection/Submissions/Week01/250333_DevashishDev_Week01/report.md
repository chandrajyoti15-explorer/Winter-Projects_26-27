# Week 1: Least-Squares Analysis of a Two-Layer Composite Bar

**ID:** 250333_DevashishDev

---

## Experimental Parameters

The following parameters were obtained from the provided experimental dataset:

| Parameter | Value |
|---|---:|
| Bar length, L | 0.1 m |
| Interface position, d | 0.0306 m |
| Cross-sectional area, A | 1 × 10⁻⁴ m² |
| Applied current, I | 0.002 A |
| Current density, J = I/A | 20 A/m² |
| Measurement noise standard deviation | 0.005 V (5 mV) |
| Number of probe positions | 25 |

---

## Part A: Physics

### A1. Why is the current density the same in both layers?

Since the current is steady and the sides of the bar are insulated, no current escapes from the bar. Therefore, the same current must pass through both layers.

As both layers have the same cross-sectional area, their current densities are also equal.

From charge conservation:

∇ · J = 0  ⇒  dJₓ/dx = 0

Hence,

J₁ = J₂ = I/A = 20 A/m²

### A2. What happens at the interface (x = d)?

At the interface, the voltage and current density remain continuous, but the electric field changes because the two layers have different conductivities.

Voltage: The voltage on both sides of the interface is the same, so there is no sudden change in potential.

Current density: It remains the same in both layers, as explained in A1.

Electric field: Since E = J/σ and the conductivities are different, the electric field changes at the interface.

The ratio of the electric fields is:

E₂/E₁ = (J/σ₂)/(J/σ₁) = σ₁/σ₂

---

## Part C: Least-Squares Fitting and Residual Analysis

### C1. Two-Parameter Fit (Without Voltage Offset)

The measured voltage data were initially fitted using the two-parameter model, with `offset=False`. In this model, the two layer resistivities are estimated without including an additional constant voltage offset.

The resulting conductivity estimates were:

| Parameter | Estimated value |
|---|---:|
| σ₁ | 0.721478 S/m |
| σ₂ | 0.189368 S/m |

The residual at each probe position was calculated as the difference between the measured and predicted voltage:

**rᵢ = vᵢ − v̂ᵢ**

The residuals were plotted in millivolts against the probe positions. A vertical reference line indicates the material interface at x = d = 0.0306 m.

![Residual plot for the two-parameter fit](figures/residuals_2param.png)

### C2. Analysis of the Two-Parameter Fit Residuals

The residual plot exhibits a pronounced systematic pattern rather than random fluctuations around zero. The residuals initially have negative values, become positive in the middle region, and subsequently decrease towards the end of the bar.

The principal numerical observations are:

- Maximum residual: approximately +61.8 mV.
- Minimum residual: approximately −108.4 mV.
- Residual RMS: 54.18 mV.
- Measurement noise standard deviation: 5 mV.

The residual RMS is approximately 10.8 times the measurement noise standard deviation. This substantial discrepancy indicates that the two-parameter model does not adequately describe the measured voltage data.

The systematic variation in the residuals suggests that the model is missing an important component. In particular, the absence of a constant voltage offset may explain the observed discrepancy.

### C3. Three-Parameter Fit (With Voltage Offset)

To investigate the effect of a constant voltage offset, the fitting procedure was repeated using `offset=True`. This model estimates the two layer resistivities along with an additional constant voltage offset, v₀.

The estimated parameters were:

| Parameter | Estimated value |
|---|---:|
| σ₁ | 0.811995 S/m |
| σ₂ | 0.184595 S/m |
| v₀ | −0.124308 V |
| Residual RMS | 0.005821 V (5.821 mV) |

The corresponding residual plot is presented below.

![Residual plot for the three-parameter fit](figures/residuals_3param.png)

Including the constant voltage offset substantially improves the residual distribution. The pronounced systematic pattern observed in the two-parameter fit is no longer present, and the residuals fluctuate approximately around zero.

The minimum residual is approximately −11.3 mV, while the maximum residual is approximately +8.2 mV. Most residuals lie relatively close to the reference levels of ±5 mV, corresponding to the measurement noise standard deviation.

The residual RMS is 5.821 mV, which is close to the specified measurement noise standard deviation of 5 mV. Individual residuals may exceed these reference levels because one standard deviation is not a strict bound on individual measurement errors.

**Model selection**

The three-parameter model is considered more appropriate for this dataset. Its residuals do not exhibit the systematic variation observed in the two-parameter model, and its residual RMS is close to the known measurement noise level.

These observations indicate that including the constant voltage offset provides a substantially better representation of the experimental measurements.

### C4. Comparison with Scikit-learn Linear Regression

The same dataset was fitted using scikit-learn's `LinearRegression()` with its default settings. The design matrix contained only the two resistivity-related columns, corresponding to `offset=False`.

The resulting conductivity estimates were:

| Parameter | Scikit-learn default |
|---|---:|
| σ₁ | 0.811995 S/m |
| σ₂ | 0.184595 S/m |

These values agree with the three-parameter least-squares fit.

The agreement is explained by the default setting `fit_intercept=True` in scikit-learn's `LinearRegression()`. This setting allows the model to estimate an additional constant intercept, even though the design matrix does not explicitly contain a column for the voltage offset.

Consequently, the default scikit-learn implementation effectively estimates three parameters: the two resistivities and the voltage offset.

When `fit_intercept=False` is specified, scikit-learn does not estimate an additional intercept, and its results agree with the two-parameter fit.

### Electric Field Calculations

Using the three-parameter fit and the current density J = 20 A/m², the electric fields in the two layers are calculated as follows:

**Layer 1:**

E₁ = J/σ₁ = 20/0.8119948628

**E₁ ≈ 24.6307 V/m**

**Layer 2:**

E₂ = J/σ₂ = 20/0.1845947489

**E₂ ≈ 108.344 V/m**

---

## Part D: Prediction and Simulation

### D1. Prediction

Prediction (committed first in predictions.md): if the probe noise doubled, the spread of my σ₁ estimate would double, because the noise enters the estimate directly.

### D2. Simulation Procedure

The three-parameter fit obtained from the original experimental dataset was used as the reference model for the simulation.

Using the original probe positions, 500 artificial datasets were generated by adding independent Gaussian noise to the predicted voltages.

Two noise conditions were considered:

1. Original noise standard deviation: 0.005 V (5 mV).
2. Doubled noise standard deviation: 0.010 V (10 mV).

Each artificial dataset was fitted using the three-parameter model. The mean and standard deviation of the resulting 500 estimates of σ₁ were then calculated separately for each noise condition.

### D3. Simulation Results

The simulation produced the following results:

| Measurement | Original noise (5 mV) | Doubled noise (10 mV) |
|---|---:|---:|
| Mean estimated σ₁ | 0.811775 S/m | 0.812556 S/m |
| Standard deviation of σ₁ estimates | 0.005092 S/m | 0.010733 S/m |
| Number of simulations | 500 | 500 |

The reference conductivity used to generate the artificial datasets was:

**σ₁, reference = 0.811995 S/m**

The ratio of the standard deviations was calculated as:

R = 0.010733 / 0.005092

**R = 2.108**

### D4. Simulation Plot and Discussion

The distributions of the estimated σ₁ values under the two noise conditions are shown below.

![Distribution of sigma1 estimates under different noise levels](figures/partD_sigma1_spread.png)

The distribution corresponding to the doubled noise level exhibits a greater spread than the distribution obtained using the original noise level. Both distributions remain centred close to the reference conductivity of 0.811995 S/m.

The calculated ratio of 2.108 indicates that doubling the measurement noise increased the standard deviation of the conductivity estimates by approximately a factor of 2.1.

### D5. Conclusion

The simulation results support the initial prediction that doubling the measurement noise approximately doubles the spread of the estimated conductivity.

The observed ratio of 2.108 is reasonably close to the predicted factor of 2. The small difference can be attributed to random variation arising from the finite number of simulated datasets and the nonlinear relationship between resistivity and conductivity.

Furthermore, the mean conductivity estimates under both noise conditions remain close to the reference value. However, the doubled noise level produces a noticeably wider distribution of estimates.

This demonstrates that increased measurement noise leads to greater uncertainty in the estimated material properties.

---

## Part E: Use of AI Tools and Reproducibility

### Use of AI Assistance

ChatGPT was used as an assistance tool during this assignment for understanding the least-squares fitting procedure, debugging and improving Python scripts, interpreting residual plots, and understanding the behaviour of scikit-learn's linear regression implementation. It was also used to assist with organizing the explanations and structuring this report.

### Verification and Corrections

One correction involved interpreting the residuals of the three-parameter model. An initial interpretation could have suggested that all residuals were within the ±5 mV measurement noise reference levels. However, inspection of the numerical residuals showed that some values exceeded these levels, with a minimum of approximately −11.3 mV and a maximum of approximately +8.2 mV.

The explanation was therefore revised to distinguish the measurement noise standard deviation from a strict bound on individual residuals.

All numerical fitting results, simulation results, and figures presented in this report were generated by executing the Python scripts on the provided experimental dataset.
