# Part D — Prediction (committing this file before writing Part D code)

If the standard deviation of the probe noise doubles, I predict that the spread (standard deviation) of the estimated conductivity σ̂1 will approximately double.

Reason: in least squares, the fitted resistivities depend linearly on the measured voltages. Doubling the voltage-noise standard deviation therefore approximately doubles the spread of the fitted resistivity. Since conductivity is the reciprocal of resistivity, for small estimation errors its spread should also scale approximately by the same factor.

This is a prediction, not the simulation result. I will compare it with the 500-trial simulation after committing this file.
