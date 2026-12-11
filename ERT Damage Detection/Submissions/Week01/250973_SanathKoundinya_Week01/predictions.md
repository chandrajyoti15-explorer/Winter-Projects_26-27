#Part D prediction

If the probe noise doubles, the spread of my estimate of sigma1 will also double, so it will grow by a factor of about 2.

The fit gives theta_hat = theta + (A^T A)^-1 A^T e, where e is the noise. The probe positions and so the matrix A stay the same, so the error in rho1 is a fixed linear combination of the noise values. Doubling the noise std doubles the std of rho1_hat. Since sigma1 = 1/rho1 and the error in rho1 is small compared with rho1, sigma1_hat behaves almost linearly near the true value, so its spread should also grow by a factor of about 2. 