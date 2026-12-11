

**Name:** Yashika Choudhary  
**Roll No:** 251211

Part A

A1.
Under steady-state conditions:

∇ · J = 0 (conservation of charges)

As it is given that the sides of the bar are insulated, current flows only along the x-direction.

dJₓ/dx = 0

Hence, the current density is constant throughout both layers.

J₁ = J₂ = I/A


A2.
At the interface x = d, electric potential (φ) and current density (J) are continuous, 
while the electric field (E) jumps (the conductivities are different).

Using Ohm's law:

J = σE

Since the current density is the same in both layers,

σ₁E₁ = σ₂E₂

Therefore,

E₂/E₁ = σ₁/σ₂



Part C

C1.
The estimated conductivities using offset=False are:

-> σ₁ = 1.132053 S/m
-> σ₂ = 0.423101 S/m

![Residuals without offset](figures/residual_without_offset.png)



C2. 
The residuals show a systematic pattern rather than random noise. They are initially negative and increase towards the interface, reaching a maximum of 46.35 mV. After the interface, they decrease sharply, reaching a minimum of -109.16 mV near the end of the bar.

The residual RMS is 49.84 mV, whereas the noise standard deviation is 5 mV. The residual RMS is approximately 9.97 times the noise standard deviation.

This indicates that the two-parameter model is incomplete and the residuals cannot be explained by random measurement noise alone.



C3. 
The estimated parameters using offset=True are:

-> σ₁ = 1.204716 S/m
-> σ₂ = 0.388779 S/m
-> v₀ = -0.144218 V
-> Residual RMS = 5.136 mV

![Residuals with offset](figures/residual_with_offset.png)

~After including the constant voltage offset, the residuals are scattered around zero with no obvious systematic pattern.
~They range from -8.94 mV to 9.81 mV.

~The residual RMS decreases from 49.84 mV to 5.136 mV, which is close to the noise standard deviation of 5 mV.

I trust the three-parameter model because it accounts for the voltage offset, removes the systematic pattern and reduces the residuals to the level of experimental noise.



C4. 
Using scikit-learn's LinearRegression() with default settings, the estimated parameters are:

-> σ₁ = 1.204716 S/m
-> σ₂ = 0.388779 S/m
-> v₀ = -0.144218 V

These results agree with the three-parameter model (offset=True).

This is because LinearRegression() uses fit_intercept=True by default. It automatically includes a constant intercept even though the design matrix contains only two columns. This intercept represents the voltage offset v₀.

Electric field calculations
Using the conductivities obtained from the offset fit:
E₁ = J/σ₁ = 16.601424 V/m
E₂ = J/σ₂ = 51.443047 V/m


Part D: 
(Prediction done in prediction.md before)
I predicted that doubling the probe noise would approximately double the standard deviation of the estimated conductivity σ₁.

Simulation results:
Using the offset fit from Part C as the reference model, I generated 500 fake datasets for each noise level.

~Noise standard deviation (V) : Standard deviation of σ₁ (S/m) 
->0.005 : 0.00476112 
->0.010 : 0.00942245 
The ratio of the two standard deviations is 1.97904, compared to the predicted ratio of 2.

Conclusion
The simulation results agree closely with prediction. Doubling the probe noise increased the spread of the estimated conductivity by a factor of 1.979 instead of exactly 2.

The difference is approximately 1.05%, which may be due to the finite number of simulations and the reciprocal relationship between conductivity and resistivity.

From this simulation, I learned that increasing measurement noise increases the uncertainty in the estimated conductivity approximately proportionally.



Part E

I used ChatGPT to \ implement the least squares functions, understand the Python code, and analyse the residual plots and simulation results.

One issue I encountered was that the initial code assumed that the uploaded files were in Colab's working directory. However, my files were uploaded to the root directory, which caused a ModuleNotFoundError. I had to modify the module search path and the data file path to resolve this error.

I executed the code in Google Colab and verified the numerical results and plots using my personalised dataset.







