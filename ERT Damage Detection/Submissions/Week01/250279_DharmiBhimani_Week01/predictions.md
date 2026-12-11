# Part D Prediction:

If the probe noise standard deviation doubles (from 0.005 V to 0.01 V), the spread (standard deviation) of $\hat{\sigma}_1$ across the 500 trials will approximately get doubled (increase by a factor of ~2).

In least squares, $\hat{\theta} = (A^T A)^{-1} A^T v$ is linear in the measurement noise vector, so doubling the noise standard deviation doubles the spread of $\hat{\rho}_1$. Because $\hat{\sigma}_1 = 1/\hat{\rho}_1$ and the noise level is small relative to the signal, error propagation gives $\text{std}(\hat{\sigma}_1) \approx \text{std}(\hat{\rho}_1)/\hat{\rho}_1^2$, which also scales by roughly a factor of 2.
