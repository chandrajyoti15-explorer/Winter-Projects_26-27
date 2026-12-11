# Week 1 report: least squares on a two-layer bar

## A1
In steady state, the current density clearly has zero divergence, div J = 0.So, The sides are insulated and the cross-section is constant, so this reduces to dJ/dx = 0 and J has the same value everywhere along the bar. Hence,It is the same in both layers.

## A2
The potential phi and the current density J are continuous at x = d. The electric field E jumps. Since J = sigma * E and J is the same on both sides, sigma1*E1 = sigma2*E2, so E2 / E1 = sigma1 / sigma2. For my data this is about 4.05, so the field in layer 2 is about four times the field in layer 1.

## C1
Fit withoutoffset: sigma1 = 1.2745S/m, sigma2 = 0.2947 S/m. The residual plot is in figures/c1_residuals_no_offset.png.

## C2
The residuals are not random. They form a curve: about +18 mV at the first probe, falling to about -23 mV at x = 0.0435 m (next to the interface), then rising to about +58 mV at the last probes near x = 0.097 m. The residual RMS is 22.8 mV, which is about 4.6 times the noise std of 5 mV, and the largest residual is more than ten times the noise. This is a systematic error in the model, not noise.

## C3
Fit with offset: sigma1 = 1.2200 S/m, sigma2 = 0.3015 S/m, v0 = 0.0653 V. The residual RMS is 4.67 mV, close to the noise std of 5 mV. The plot (figures/c3_residuals_with_offset.png) shows residuals between about -9 and +12 mV with no trend on either side of the interface. With 25 probes and 3 fitted parameters, the expected RMS for pure noise is about 5 * sqrt(22/25) = 4.69 mV, which matches. I trust the offset model: it removes the pattern and leaves residuals the size of the noise. The data have a constant shift of about 65 mV that the zero-offset model cannot represent, because it forces the voltage to be 0 at x = L.

From the offset fit: E1 = J / sigma1 = 16.39 V/m and E2 = J / sigma2 = 66.33 V/m, with J = 20 A/m^2.

## C4
scikit-learn's LinearRegression() gives sigma1 = 1.2200 and sigma2 = 0.3015, the same as my fit with offset. By default it uses fit_intercept=True, so it adds its own intercept (0.0653) even though my design matrix has no column of ones. With fit_intercept=False it fits the same model as my no-offset fit.

## D
Prediction (committed before running any code): the spread of sigma1 doubles when the noise doubles, possibly slightly more than double.

Result from 500 fake datasets, using my offset fit as the truth: the std of sigma1 is 0.00692 S/m at noise_std (5 mV) and 0.01279 S/m at twice the noise (10 mV). The ratio is 1.85.

The main prediction holds roughly, since the spread grew by a factor close to 2. The part about the ratio being slightly above 2 was wrong, because the result is below 2. The bend in 1/rho is small here (the spread of sigma1 is only about 0.6% of sigma1), so it can only change the ratio by a fraction of a percent. With 500 datasets each std has about 3% sampling error, which gives the ratio an uncertainty of about 0.09, and 1.85 is within about two of those units of 2. I think the difference is mostly sampling error, but I did not test this.

## AI use
I used Claude (an AI assistant) to understand the problem, to get a first version of the four functions in week01.py and the analysis scripts, and to cross-check some of the numbers. I wrote my own Part D prediction and committed it before running any Part D code.