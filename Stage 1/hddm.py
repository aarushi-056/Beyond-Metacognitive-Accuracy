import pandas as pd
import hddm
data = pd.read_excel("/tmp/hddm_prev_conf.xlsx")
data = data.rename(columns= {"confidence": "prev_conf"})

data["group_prev_conf"] = (
    data["group"].astype(str) + "_"
    + data["prev_conf"].astype(str)
)
print(data["group_prev_conf"].unique())
n_chains = 5
n_samples = 10000
burn = 2000
#Model 1 v ~ group
model1_chains = []
for i in range(n_chains):
    m= hddm.HDDM(data, depends_on ={"v":"group"},include=["v", "a", "t"])
    m.find_starting_values()
    m.sample(n_samples, burn = burn, dbname=f"model1_chain{i}.db", db="pickle")
    model1_chains.append(m)
gr1 = hddm.analyze.gelman_rubin(model1_chains)
print("Model 1 Gelman-Rubin statistics:")
print(gr1)
print("bazinga1")
model1 = model1_chains[0]
model1.print_stats()

#Model 2 v ~ group, a ~ prev_conf
model2_chains = []
for i in range(n_chains):
    m = hddm.HDDM(data, depends_on={"v":"group", "a":"prev_conf"}, include=["v", "a", "t"])
    m.find_starting_values()
    m.sample(n_samples, burn = burn, dbname=f"model2_chain{i}.db", db="pickle")
    model2_chains.append(m)
gr2 = hddm.analyze.gelman_rubin(model2_chains)
print("Model 2 Gelman-Rubin statistics:")
print(gr2)
print("bazinga2")
model2 = model2_chains[0]
model2.print_stats()

#Model 3 v ~ group, a ~ group ~prev_conf
model3_chains = []
for i in range(n_chains):
    m = hddm.HDDM(data, depends_on={"v":"group", "a":"group_prev_conf"}, include=["v", "a", "t"])
    m.find_starting_values()
    m.sample(n_samples, burn = burn, dbname=f"model3_chain{i}.db", db="pickle")
    model3_chains.append(m)
gr3 = hddm.analyze.gelman_rubin(model3_chains)
print("Model 3 Gelman-Rubin statistics:")
print(gr3)
print("bazinga3")
model3 = model3_chains[0]
model3.print_stats()

#Model 4 v~group x prev_conf, a~group x prev_conf
model4_chains = []
for i in range(n_chains):
    m = hddm.HDDM(data, depends_on={"v":"group_prev_conf", "a":"group_prev_conf"}, include=["v", "a", "t"])
    m.find_starting_values()
    m.sample(n_samples, burn = burn, dbname=f"model4_chain{i}.db", db="pickle")
    model4_chains.append(m)
gr4 = hddm.analyze.gelman_rubin(model4_chains)
print("Model 4 Gelman-Rubin statistics:")
print(gr4)
print("bazinga4")
model4 = model4_chains[0]
model4.print_stats()
#Model 5 v~group x prev_conf, a~group x prev_conf, t~ group
#model5_chains = []
#for i in range(n_chains):
   # m = hddm.HDDM(data, depends_on={"v":"group_prev_conf", "a":"group_prev_conf", "t":"group"}, include=["v", "a", "t"])
   # m.find_starting_values()
   # m.sample(n_samples, burn = burn, dbname=f"model5_chain{i}.db", db="pickle")
   # model5_chains.append(m)
#gr5 = hddm.analyze.gelman_rubin(model5_chains)
#print("Model 5 Gelman-Rubin statistics:")
#print(gr5)
#print("bazinga5")
#model5 = model5_chains[0]
#model5.print_stats()

model1.gen_stats().to_csv("model1_parameters.csv")
model2.gen_stats().to_csv("model2_parameters.csv")
model3.gen_stats().to_csv("model3_parameters.csv")
model4.gen_stats().to_csv("model4_parameters.csv")
#model5.gen_stats().to_csv("model5_parameters.csv")
print(f"Model 1 DIC: {model1.dic:.2f}")
print(f"Model 2 DIC: {model2.dic:.2f}")
print(f"Model 3 DIC: {model3.dic:.2f}")
print(f"Model 4 DIC: {model4.dic:.2f}")
#print(f"Model 5 DIC: {model5.dic:.2f}")

model1 = model1_chains[0]
model1.save("model1.hddm")

model2 = model2_chains[0]
model2.save("model2.hddm")

model3 = model3_chains[0]
model3.save("model3.hddm")
model4 = model4_chains[0]
model4.save("model4.hddm")
#model5 = model5_chains[0]
#model5.save("model5.hddm")
print(gr1, gr2, gr3, gr4)
print("bazinga.hddm.saved")


dic_table = pd.DataFrame({
    "Model": [
        "Model 1: v~group",
        "Model 2: v~group, a~prev_conf",
        "Model 3: v~group, a~group_prev_conf",
        "Model 4: v,a~group_prev_conf",
        #"Model 5: v,a~group_prev_conf, t~group"
    ],
    "DIC": [
        model1.dic,
        model2.dic,
        model3.dic,
        model4.dic,
        #model5.dic
    ]
})

dic_table = dic_table.sort_values("DIC")

print(dic_table)

dic_table.to_csv("model_dic_table.csv", index=False)


print("Saved model_dic_table.csv") 
print("bazinga.csv")
