# Week 1 – Part D prediction

**Prediction:** if the probe noise doubles, the spread (standard deviation) of my estimate of σ1 will
roughly **double** (grow by a factor of about 2, maybe slightly more).

**Reasoning:** the model is linear in the resistivities, so the fitted ρ1 is a fixed linear combination of the
noisy voltages: ρ̂ = (AᵀA)⁻¹Aᵀv. The matrix A (probe positions, d, L, J) does not change when only the noise
changes, so std(ρ̂1) is proportional to the noise std. Doubling the noise therefore doubles std(ρ̂1).
σ̂1 = 1/ρ̂1 is a slightly nonlinear function of ρ̂1, but for small noise it is almost linear
(std(σ̂1) ≈ σ1² · std(ρ̂1)), so std(σ̂1) should also be about 2×.
