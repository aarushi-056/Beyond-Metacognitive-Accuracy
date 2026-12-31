import pandas as pd
from scipy import stats 
from scipy.stats import ttest_ind
import numpy as np

data = pd.read_excel("hddm_stage2.xlsx")

part_tau = ( data.groupby((["subj_idx","group"])) ["tau"].mean().reset_index())
hc= part_tau.loc[part_tau["group"] =="HC", "tau"]
ssd = part_tau.loc[part_tau["group"] == "SSD", "tau"]

print("participant mean tau")
print (f"HC (n= {len(hc)}):")
print (f"mean = { hc.mean():.3f}s") 
print (f"\nSSD (n = {len(ssd)}):")
print(f"  Mean = {ssd.mean():.3f} s")
print(f"  SD   = {ssd.std(ddof=1):.3f} s") #ddof-> delta degrees of freedom

#Welch's t test 
t_stat, p_val = ttest_ind(hc, ssd, equal_var = False)
print("\nWelch's t-test")
print(f"t = {t_stat:.3f}") 
print (f"p = {p_val:.4f}") 

#Cohen's d 
n1, n2 = len(hc), len(ssd)
pooled_sd = np.sqrt(
    ((n1 - 1) * hc.var(ddof=1) + (n2 - 1) * ssd.var(ddof=1))
    / (n1 + n2 - 2))

d= (hc.mean() - ssd.mean()) /pooled_sd
print (f"Cohen's d = {d:3f}") 

