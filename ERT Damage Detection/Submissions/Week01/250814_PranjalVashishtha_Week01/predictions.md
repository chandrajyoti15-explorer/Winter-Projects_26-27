# Part D prediction

**Prediction:** If the probe noise doubles, the spread (standard deviation) of my
estimate of sigma1 would double, a factor of 2.

**Reasoning:** The fitted resistivities are a linear function of the measured
voltages, so noise of size s in v gives noise of size c*s in rho1-hat, and doubling
s doubles the spread of rho1-hat. Since sigma1-hat = 1/rho1-hat is smooth, for small
noise std(sigma1-hat) ~ sigma1^2 * std(rho1-hat), which also doubles. The only
deviation I expect is a slightly larger-than-2 factor if the noise is big enough
for the 1/rho nonlinearity to matter.
