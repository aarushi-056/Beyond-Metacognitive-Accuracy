import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

trace = az.from_netcdf ("stage2_trace.nc")
data= pd.read_excel("hddm_stage2.xlsx")

conf = data["confidence"].values
delta = trace.posterior ["delta"]
hc_delta = (delta.sel(delta_dim_0 = 0).values.flatten())
ssd_delta = (delta.sel(delta_dim_0=1).values.flatten())

plt.hist(hc_delta,bins = 50, alpha=0.5, label = "HC")

plt.hist(ssd_delta,bins = 50, alpha= 0.5, label ="SSD")
plt.xlabel(r"$\delta$")
plt.ylabel("Posterior samples") 
plt.legend()
plt.savefig("figures/delta_groups.png", dpi = 300, bbox_inches= "tight")
plt.close()

delta_diff = (delta.sel(delta_dim_0 = 1) - delta.sel(delta_dim_0= 0))
print("Mean difference:", float(delta_diff.mean()))
print("P(SSD > HC):", float((delta_diff > 0).mean()))

plt.hist(delta_diff.values.flatten(), bins =50)
plt.axvline(0, linestyle = "--")
plt.xlabel(r"$\delta_{SSD}- \ delta_{HC}$")
plt.ylabel("Posterior samples")
plt.savefig("figures/delta_differences.png") 
plt.show()

ppc = az.from_netcdf("stage2_ppc.nc")
predicted_conf = (ppc.posterior_predictive["confidence"].values.flatten())
plt.figure(figsize = (6,4))
plt.hist(conf, bins= 50, alpha = 0.5, label = "Observed")
plt.hist(predicted_conf, bins= 50, alpha = 0.5, label = "Predicted") 

plt.xlabel("confidence")
plt.ylabel("frequency")
plt.legend()
plt.tight_layout()
plt.savefig("figures/confidence_ppc.png")
plt.show()
