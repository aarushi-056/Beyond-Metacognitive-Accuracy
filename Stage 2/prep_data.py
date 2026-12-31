import pandas as pd
data = pd.read_excel("hddm_data.xlsx")
data = data.rename(columns={
            "participant_id": "subj_idx", 
            "trial_number" : "trial", 
            "confidence_01": "confidence",
})
stage2_data= data[
    [ "subj_idx", "trial", "group", "decision_rt", "tau", "choice", "confidence"]

]
stage2_data = stage2_data.dropna()

stage2_data.to_excel( "hddm_stage2.xlsx", index= False)
print(stage2_data.head())
print("bazinga") 
