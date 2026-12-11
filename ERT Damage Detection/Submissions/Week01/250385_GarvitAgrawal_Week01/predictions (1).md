# Part D prediction

**Prediction:** if the probe noise doubles, the spread (standard deviation) of my estimate of σ1 will roughly **double** (grow by a factor of 2).

**Reasoning:** the least-squares estimate is linear in the data, m̂ = (GᵀG)⁻¹Gᵀv, so the noise in ρ̂1 is a fixed linear combination of the probe noise, and its std scales exactly with noise_std. σ1 = 1/ρ1 is nonlinear, but for small errors δσ1 ≈ σ1²·δρ1, so its spread also scales by ≈ 2. It may be slightly more than 2, because the 1/ρ curvature matters more at larger noise.
