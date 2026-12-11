# Part D prediction (written before any Part D code)

**If the probe noise doubles, the spread (std) of my estimate of sigma1 will roughly double (factor of ~2).**

Reasoning: the fit is linear, theta_hat = (A^T A)^-1 A^T v, so the error in theta_hat is a fixed linear map of the noise and its std scales exactly with noise_std. Doubling the noise doubles the std of rho1_hat. sigma1 = 1/rho1 is a mild nonlinear map, but the relative error of rho1 is small, so sigma1_hat's spread should also be close to 2x (slightly off because of the 1/rho nonlinearity).
