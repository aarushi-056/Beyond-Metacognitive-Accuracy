import pymc  as pm
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
import arviz as az 
import os
import xarray as xr


data = pd.read_excel("hddm_stage2.xlsx") 
tau = data["tau"].values
conf = data["confidence"].values

conf = np.clip(conf, 1e-5, 1 - 1e-5) 
n_trials = len(conf) 
with pm.Model() as stage2_model: 
    #Eqn 12 from Pleskac and Busemeyer: E(L_tc) = theta_A + delta * tau
    theta = pm.HalfNormal( "theta", sigma= 2) #starting evidence at beginning of Stage 2
    delta = pm.Normal("delta", mu = 0, sigma = 1) # drift rate after decision
    
    mu_L = theta + delta * tau

    #Eqn 13 from Pleskac and Busemeyer : Var(L_tc) = sigma ^2 * tau
    #SD = sqrt(tau); sigma = 1
    sigma_L = pm.math.sqrt(tau) #standard deviation of L_tc

    #Latent confidence evidence: Eqn 12 +Eqn 13
    #L_tc ~ Normal(theta + delta * tau, sigma^2*tau)
    #non-centered parameterisation: 
    #L_tc = my_L + sigma_L * z ; where z ~ Normal (0, 1) 
    z= pm.Normal("z", mu= 0, sigma = 1, shape = n_trials) 
    L_tc= pm.Deterministic( "L_tc", mu_L + sigma_L * z)

    #Eqn 14 from Pleskac and Busemeyer: Pr(conf_j)=P(c_j < L_tc < c_j+1)
    # Deviation from original, continuous confidence: conf = phi(L_tc)
    confidence_mean = pm.Deterministic("confidence_mean", pm.math.invprobit(L_tc))

    #observation model 
    confidence_noise = pm.HalfNormal( "confidence_noise", sigma = 0.2)
    confidence = pm.Normal("confidence", mu = confidence_mean, sigma = confidence_noise, observed= conf) 

    trace = pm.sample( draws = 2000, tune = 1000, chains = 4, target_accept = 0.9) 

    print(az.summary( trace, var_names = [ "theta", "delta", "confidence_noise"]))

os.makedirs("figures", exist_ok=True)

pred = trace.posterior["confidence_mean"].mean(dim=("chain","draw"))

plt.scatter(conf,pred)

plt.xlabel("Observed confidence")
plt.ylabel("Predicted confidence")
plt.show()


summary = az.summary( trace, var_names =["theta", "delta", "confidence_noise"])
print(summary)
trace.to_netcdf("stage2_trace.nc")
summary.to_csv("stage2_paramter_summary.csv")
