# Part D Prediction

If the probe noise doubled, the standard deviation of my estimate of $\sigma_1$ would **increase by a factor of 2 (double)**.

**Reasoning:** In linear least squares, the standard deviation of the fitted resistivity $\hat{\rho}_1$ scales linearly with the probe noise standard deviation. By first-order error propagation on $\hat{\sigma}_1 = 1/\hat{\rho}_1$, $\text{SD}(\hat{\sigma}_1) \approx \sigma_1^2\,\text{SD}(\hat{\rho}_1)$, so the spread of $\hat{\sigma}_1$ also doubles when noise doubles.