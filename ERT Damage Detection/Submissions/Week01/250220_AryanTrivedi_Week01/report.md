# week 1: assignment 
Name-Aryan Trivedi  
Github username-aryantrivedi0798-cmyk

## Part A: Physics

**A1**: Under steady state,we knew that there is no accumulation of charges,so by the conservation of charges we get,$\nabla \cdot \mathbf{J}=0$.
since in this case current flows in x direction only this reduces to $\frac{dJ}{dx}=0$.hence current density is constant along the bar.

**A2**: At the interface x=d , curret density J and electric potential $\phi$ are continuous but electric field E is not continuous as  $J=\sigma E$ and since J is same on both side while conductity is different on both sides so there is a jump in E.
using $J=\sigma E$ we get $\frac{E_2}{E_1}=\frac{\sigma_1}{\sigma_2}$.

## PART B: Fit and Explain


**C1:** when i use two paramter model with offset=false,values of conductivities are-  
- $\sigma_1 $ = 1.1647382849762324
- $\sigma_2 $ = 0.09964827692273337  
![Residuals without offset](figures/residuals_2param.png)  

**C2:** as per the plot it is clear that sign of residual goes from negative to postive and then to negative, so there is a pattern in residual which depends on x as we go near to interface residual become positive and when we go away from it it become negative.maximum and minimum residual are 31.54911mV and -60.27032mV.  
Also,the residual RMS comes out be 26.706mV which is nearly five times of noise standard deviation and for the good model,our residual RMS should be close to noise standard model.Hence,our model is missing something.  

**C3:** on refitting with offset=True,i get $\sigma_1$= 1.2269 S/m , $\sigma_2$ = 0.09800 S/m, $v_0 = -0.101351$ V and residual RMS value is 3.312576mV.in this case residual RMS is now close to noise standard deviation so in this case residual shows a random noise and this is better model as compared to previous model where in previous residual RMS is very much higher as compared to this one and also in previous one residual are showing pattern as well which is not the case here. so i preffered this model.
![Residuals with offset](figures/residuals_3param.png)  

**C4:** using default scikit linear regression i get $\sigma_1$= 1.226931 S/m,$\sigma_2$=0.098002 S/m and  $v_0 = -0.1013514$ V.It agrees with 3 parameter model.  
This is because the default setting of LinearRegression() is fit_intercept=True, which automatically includes a constant intercept even though the supplied design matrix contains only two columns.  
using offset fit,i get E1=16.3008 V/m and E2=204.07566 V/m.

## Part D: Predict and Check ##

my prediction was that the spread of $\sigma_1$ will double if we double the noise of voltage  
spead in $\sigma_1$ with original noise is 0.004855 and spread with double noise is 0.010489 and ratio of these two is 2.16 which is nearly equal to our predicted value of 2.  
From this experiment, I learned that the uncertainty in
the estimated physical parameters can be predicted by
understanding how measurement noise propagates through
the inverse model. The simulation results show that
even though conductivity is nonlinearly related to
resistivity, its uncertainty scales approximately linearly
with measurement noise for the given noise levels.
This shows that linear error propagation is a
reasonable approximation for small noise, but
may not remain valid for larger measurement errors.  
## Part E: AI use and Hygiene
 
I used AI to learn how to create md file like i learn the syntax of how to write the md file,i used it to help me write the code of part C and part D as i had the idea of what to do in the code i used AI to know the functions,libraries which can help me to do that task,after generating all the results i cross checked my numeric results,and used it to understand how to load the dataset.
i modified the dataset path to make it work with the repository structure.earlier,ai recommend me to use plt.show() but using this cause the execution to pause,but since the plot was already saved with plt.savefig() i replaced the plt.show() with plt.close() so code can execute without any pause.