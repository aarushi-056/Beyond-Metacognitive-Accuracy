import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression


df = pd.read_excel("hddm_data.xlsx")

# Clean
df = df[df["accuracy"].isin([0,1])]
df = df.dropna(
    subset=["participant_id", "confidence_01", "accuracy", "group"]
)

df["accuracy"] = df["accuracy"].astype(int)


# ==========================================================
# Get participant-level logistic slopes
# ==========================================================

slopes = []

for (subj, group), g in df.groupby(
    ["participant_id", "group"]
):

    if g["accuracy"].nunique() < 2:
        continue

    X = g["confidence_01"].values.reshape(-1,1)
    y = g["accuracy"].values


    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=1000
    )

    model.fit(X,y)

    slopes.append({
        "participant": subj,
        "group": group,
        "slope": model.coef_[0][0]
    })


slopes = pd.DataFrame(slopes)


# ==========================================================
# Figure 1: Distribution of calibration slopes
# ==========================================================

plt.figure(figsize=(6,5))

for i, group in enumerate(["HC","SSD"]):

    vals = slopes[
        slopes["group"] == group
    ]["slope"]

    plt.scatter(
        np.random.normal(i,0.05,len(vals)),
        vals,
        s=50
    )

    plt.scatter(
        i,
        vals.mean(),
        s=150,
        marker="_"
    )


plt.xticks(
    [0,1],
    ["HC","SSD"]
)

plt.ylabel(
    "Logistic calibration slope"
)

plt.title(
    "Participant-level confidence–accuracy coupling"
)

plt.tight_layout()

plt.savefig(
    "group_calibration_slopes.png",
    dpi=300
)


# ==========================================================
# Figure 2: Group-level predicted accuracy curves
# (based on participant models)
# ==========================================================

plt.figure(figsize=(7,5))

confidence_values = np.linspace(
    0,
    1,
    100
).reshape(-1,1)


for group in ["HC","SSD"]:

    predictions = []

    for subj, g in df[df.group==group].groupby(
        "participant_id"
    ):

        if g["accuracy"].nunique() < 2:
            continue

        X = g["confidence_01"].values.reshape(-1,1)
        y = g["accuracy"].values


        model = LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=1000
        )

        model.fit(X,y)

        predictions.append(
            model.predict_proba(confidence_values)[:,1]
        )


    predictions = np.array(predictions)

    mean_curve = predictions.mean(axis=0)
    sem_curve = predictions.std(axis=0)/np.sqrt(
        predictions.shape[0]
    )


    plt.plot(
        confidence_values,
        mean_curve,
        linewidth=3,
        label=group
    )

    plt.fill_between(
        confidence_values.flatten(),
        mean_curve-sem_curve,
        mean_curve+sem_curve,
        alpha=0.2
    )


plt.xlabel(
    "Confidence"
)

plt.ylabel(
    "Probability correct"
)

plt.title(
    "Group-level confidence calibration"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "group_confidence_calibration_curves.png",
    dpi=300
)

plt.show()
