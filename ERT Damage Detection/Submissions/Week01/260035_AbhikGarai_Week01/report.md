Part A: Physics

A1. Why is the current density J the same in both layers?

Answer: The current density J is same in both layers because charge cannot accumulate at a point . As ∇·J = 0, J must be constant, so that its gradient is zero.

A2. At the interface x = d, which of φ, E and J is continuous, and which jumps? Write E2/E1 in terms of σ1 and σ2.

Answer: At the interface, J must be continuous as stated in the previous question.So,
J1 = J2 => σ1*E1 = σ2*E2 => E2/E1 = σ1/σ2

Part B : Code

The code is written in week01.py

Part C: Fit and Explain

C1: After fitting the data with offset= False, we get the following values of sigma1 and sigma2:
sigma1=1.488e+00, sigma2=2.415e-01

C2: After looking at the residual plot, it can be observeed that it is not random noise but it follows a pattern. 
Comparing it with noise_std, we see that the rms of residuals is 3.468e+01 mV and the noise_std is 5.000 mV, whuch clearly shows that the rms is quite higher than noise_std(about 7 times higher).So this might be due to misspecification of the model.

C3: Refitting the model with offset=True, the values are:
sigma1=1.851e+00, sigma2=2.307e-01, v0=-7.369e-02
residual rms = 3.833e-03 V, 3.833e+00 mV
Comparing the RMS with noise_std, the RMS is quite close to the noise_std(5.000 mV) , so the model is according to the specifications.

C4: After fitting the same data with scikit-learn's LinearRegression(), we observe that it agrees with the model fitted with offset=True.
The setting which makes the LinearRegression model to match with out offset model is that by default, sklearn's LinearRegression model has fit_intercept=True.This automaticallyappends a column od ones to the feature matrix andfits an intercept term which equals v0.
The electric values from the offset fit are:

E1=5.402e+00 V/m, E2=4.334e+01 V/m

Part D : Predict and then check

After making a fake dataset with noise= noise_std and then fitting and taking the standard deviation and then with twice the noise, I got these values:

Std of sigma1_hat (1x noise): 3.622474e-02 S/m
Std of sigma1_hat (2x noise): 7.482986e-02 S/m
Ratio (2x / 1x):              2.0657

I had predicted that on doubling the noise, we would get double the value of sigma1 and the experiment showed similar results as taking the standard deviation of 500 values yielded a ratio of almost 2.
So, we understood the relations between different parameters of a linear model.

Part E: AI Use and Hygiene

I tried to write the code by myself using the examples from the lecture, few codes were similar, the autocomplete feature in vs code helped me as well. for doing the code in part D, I asked Gemini to write the code for me as I did not understand the procedure properly and then after reading the code properly, I understood pretty well.I also used AI for some help in file architecture, data loading and some technicalities while submitting.
It did not go wrong as such anywhere, just while making the predicted v during fitting the data with offset=False, I was not extracting the correct v_predicted, I cross-questioned and made some changes in the code to make it right.
