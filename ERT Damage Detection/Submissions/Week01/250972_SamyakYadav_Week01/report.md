# Week 1 report: least squares on a two-layer composite bar

**ID:** 250972_SamyakYadav · **Data:** `Assignments/Week01/data/250972_SamyakYadav.npz`

My setup: N = 25 probes between x = 0.27 cm and 9.23 cm, interface d = 3.54 cm, L = 10 cm, I = 1 mA, A = 10⁻⁴ m², so **J = I/A = 10 A/m²**. `noise_std` = 5 mV.
7 probes are in layer 1 (x < d) and 18 are in layer 2.

All numbers below come from `run_week01.py`, which uses the functions in `week01.py` and writes `figures/` and `answers.json`. Run it with `py run_week01.py`.

---

## Part A: Physics

**A1. Why is J the same in both layers?**
In steady state no charge piles up anywhere, so ∇·**J** = 0. The sides are insulated, so **J** only has an x-component and ∇·**J** = dJₓ/dx = 0, which means Jₓ is constant along the whole bar, including across the interface.
Physically, the same current I that enters layer 1 has to leave through layer 2, through the same area A, so J = I/A in both layers.

**A2. What is continuous at x = d?**

- **J** (the normal component) is **continuous**, from A1.
- **φ** is **continuous**: a jump in potential would need an infinite field at the interface.
- **E** **jumps**: by Ohm's law E = J/σ, and J is the same on both sides, so

  $$\frac{E_2}{E_1} = \frac{J/\sigma_2}{J/\sigma_1} = \frac{\sigma_1}{\sigma_2}$$

  The jump in E is caused by a thin layer of surface charge that builds up at the interface.
  In my data (offset fit), E₂/E₁ = 25.14 / 10.56 = **2.38** = σ₁/σ₂. This shows up as the voltage falling about 2.4× more steeply per cm in layer 2.

---

## Part C: Fit and explain

### C1. Two-parameter fit (no offset)

|              | value                      |
| ------------ | -------------------------- |
| σ₁           | **1.0667 S/m**             |
| σ₂           | **0.3769 S/m**             |
| residual RMS | 23.2 mV (4.65 × noise_std) |

![C1 residuals](figures/C1_residuals_2param.png)

### C2. Is it random noise?

**No, there is a clear pattern.** If the residuals were noise, they would scatter within about ±5 mV (the green band), change sign often, and show no trend. Instead:

- The RMS is **23.2 mV, 4.65× noise_std**. Pure noise would give about 5 mV.
- The residuals follow a smooth **U/V shape**: about **+9 mV** near x = 0.3 cm, down to about **−20 to −23 mV** around x = 2.3–4.1 cm (on both sides of the interface), back through 0 near x = 5–5.7 cm, then rising steadily to **+48 to +53 mV** at the grounded end (x = 9.1–9.2 cm).
- They change sign only **4 times in 24 gaps**. Independent noise would change sign about 12 times.
- The worst misfit is at the end nearest ground, where the model _forces_ φ(L) = 0. The data there sit about 50 mV above the model.

So the model is missing something. The large positive residuals near x = L suggest that the measured voltages have a constant shift that the model doesn't allow for. The fit tries to absorb that shift by tilting both lines, which pushes σ₁ up and σ₂ down. That tilting is what creates the U shape.

### C3. Three-parameter fit (with offset v₀)

|              | value                          |
| ------------ | ------------------------------ |
| σ₁           | **0.9467 S/m**                 |
| σ₂           | **0.3977 S/m**                 |
| v₀           | **+61.7 mV**                   |
| residual RMS | **5.68 mV (1.14 × noise_std)** |

![C3 residuals](figures/C3_residuals_3param.png)

With v₀ the residuals look like noise. The RMS is 5.68 mV, close to the 5 mV noise_std; the version adjusted for the 3 fitted parameters, √(SSR/(N−3)), is 6.05 mV. The sign changes **17 times in 24 gaps**, about what random noise gives, and there is no trend across the bar or at the interface. **16 of 25 points (64%)** fall inside ±5 mV, close to the 68% expected for Gaussian noise. The largest residuals (+13.9 mV at x = 8.2 cm, +12.1 mV and −9.5 mV at the two nearly-coincident probes at x ≈ 2.3 cm) are about 2–3 σ, which is plausible for 25 samples.

The fitted v₀ = 61.7 mV matches the C1 residual of about +50 mV at the ground end: the data never actually reach 0 V at x = L.
A constant offset like this could come from a contact potential at the electrodes, or from the voltmeter's reference not being exactly at the grounded end.

**I trust the 3-parameter model.** Its residuals match the known noise level and show no structure, while the 2-parameter model's residuals are 4.65× too large and systematic.
Leaving out v₀ doesn't only make the fit worse. It **biases** both conductivities: σ₁ is over-estimated by 13% (1.067 vs 0.947) and σ₂ is under-estimated by 5% (0.377 vs 0.398).

![data and both fits](figures/data_and_fits.png)

### C4. scikit-learn `LinearRegression()`

On `design_matrix(..., offset=False)` with default settings, scikit-learn gives σ₁ = 0.94669 S/m and σ₂ = 0.39770 S/m with intercept 0.06173 V. **This agrees with my offset (3-parameter) fit**, to about 12 significant figures, not with the 2-parameter fit.

The setting responsible is **`fit_intercept=True`**, which is the default. scikit-learn adds its own constant column, so even with only two columns in my matrix it fits ρ₁, ρ₂ _and_ an intercept, and that intercept is exactly v₀.
With `LinearRegression(fit_intercept=False)` it gives 1.06673 and 0.37691, the same as my 2-parameter fit.

### Fields (offset fit)

E₁ = J/σ₁ = **10.56 V/m**, E₂ = J/σ₂ = **25.14 V/m**.

---

## Part D: Predict, then check

**Prediction** (committed first in `predictions.md`): doubling the noise **doubles** the spread of σ̂₁, a factor of 2. The least-squares estimate is linear in the data, and 1/ρ is close to linear for small errors.

**Check.** I used my offset fit (σ₁ = 0.9467, σ₂ = 0.3977, v₀ = 0.0617) as the truth. I made 500 fake datasets at my 25 probe positions with Gaussian noise, fitted each with `offset=True`, and took the standard deviation of the 500 σ̂₁ values (random seed 250972).

| noise                 | std(σ̂₁)         | mean σ̂₁ |
| --------------------- | --------------- | ------- |
| noise_std = 5 mV      | **0.01176 S/m** | 0.94718 |
| 2 × noise_std = 10 mV | **0.02304 S/m** | 0.94646 |
| **ratio**             | **1.96**        |         |

**What I learned.** The ratio of 1.96 is close to my prediction of 2.
The difference is about the size expected from using only 500 samples. The standard deviation of 500 samples has roughly 1/√(2·499) ≈ 3% relative error, so the ratio of two of them is uncertain by about 4.5%, and 1.96 is within one standard error of 2.
I also guessed that nonlinearity might push the ratio slightly _above_ 2. That effect is far too small to see here: with σ₁ uncertain by only 1–2%, 1/ρ is essentially linear.
As a cross-check, linear error propagation, std(σ̂₁) ≈ σ₁² · noise_std · √[(AᵀA)⁻¹]₁₁, predicts 0.01169 S/m at 1× noise, within 1% of the simulation.
The mean of σ̂₁ stays at the truth at both noise levels, so more noise makes the estimate less precise but not biased.

---

## Part E: AI use

**What I used AI for:**
I used Claude (Anthropic's AI assistant) for a large part of this assignment. It implemented the four functions in `week01.py`, wrote `run_week01.py` (fits, plots, scikit-learn comparison, Monte Carlo), and drafted this report and `predictions.md` from the numbers the script produced. I reviewed the outputs and plots.

**One thing it got wrong or I had to change:**
Its first version of the analysis script imported a function (`solve_lstsq`) that it never used, which had to be removed. Its Part D prediction also expected the ratio to be "very slightly above 2" because σ = 1/ρ is nonlinear. The simulation gave 1.96, which showed that this effect is negligible at my noise level and that the leftover difference is Monte Carlo sampling error.
