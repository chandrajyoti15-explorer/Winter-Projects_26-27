# Part D prediction (written before running any simulation)

**Prediction:** if the probe noise doubles, the spread of my estimate of sigma1 will **double** (grow by a factor of 2).

**Reasoning:** the fitted resistivities are a linear function of the data, theta_hat = (A^T A)^-1 A^T v. So noise of size s in v gives noise of size k*s in rho1_hat, with k fixed by the probe positions. Doubling s doubles the spread of rho1_hat. Since sigma1 = 1/rho1_hat, a small error in rho1 changes sigma1 by about -d(rho1)/rho1^2, which is also proportional to the error, as long as the spread is small compared with rho1. So the spread of sigma1_hat should also double.
