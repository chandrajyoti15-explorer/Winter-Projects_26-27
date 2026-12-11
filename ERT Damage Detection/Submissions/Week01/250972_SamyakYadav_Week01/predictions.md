# Part D: prediction (committed before any Part D code)

**Question.** If the probe noise doubled, how would the spread of my estimate of σ₁ change?

**Prediction: the spread (standard deviation) of σ̂₁ would double, a factor of 2.**

**Reasoning.** The least-squares solution is linear in the data: θ̂ = (AᵀA)⁻¹Aᵀv, with A fixed by the probe positions.
So the random error in ρ̂₁ is a fixed linear combination of the probe noise, and its standard deviation scales directly with `noise_std`.
σ̂₁ = 1/ρ̂₁ is not linear, but for small errors std(σ̂₁) ≈ std(ρ̂₁)/ρ₁², which also scales with the noise.
The nonlinearity might make the ratio very slightly above 2, but I expect it to be close to 2.0.
