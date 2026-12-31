"""
03_descriptive.py
-----------------
Firewalled descriptive statistics on the post-trial-exclusion sample.

Firewall rules
--------------
- Input: preprocessed.pkl filtered to exclude_trial == False only.
- No burn-in exclusion applied (staircase was pre-calibrated; see methods).
- This script does NOT import from or depend on any modelling script.
- Output does NOT feed into any downstream fitting script.
- Group comparisons are computed here and nowhere else.

Variables summarised
--------------------
Per participant (mean and SD across valid trials):
  confidence_01       : rescaled VAS [0, 1]
  accuracy            : proportion correct (excluding sentinel trials, accuracy == 99)
  decision_rt         : decision reaction time (seconds)
  tau                 : reach duration / interjudgment time (seconds)

Group-level summaries (mean of participant means, mean of participant SDs):
  SSD vs HC for each variable above.

Between-group tests (precommitted)
-----------------------------------
Welch two-sample t-test (unequal variance, unequal N) with Cohen's d
for each variable. Cohen's d computed using pooled SD weighted by
(n-1), following Hedges & Olkin (1985). This matches the approach
used in Faivre et al. (2021).

Output
------
  data/descriptive_stats.csv   — one row per participant, all summaries
  data/group_comparisons.csv   — one row per variable, test statistics

References
----------
  Faivre et al. (2021) J Psychiatry Neurosci — source null findings to replicate
  Welch (1947) Biometrika — unequal variance t-test
  Hedges & Olkin (1985) Statistical Methods for Meta-Analysis — Cohen's d
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

# ── Configuration ─────────────────────────────────────────────────────────────
IN_PATH  = Path("data/preprocessed.pkl")
OUT_DIR  = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Variables to summarise per participant
# Each entry: (column_name, label, exclude_sentinel)
# exclude_sentinel: if True, also exclude accuracy == 99 trials for this variable
VARIABLES = [
    ("confidence_01", "confidence",   False),
    ("accuracy",      "accuracy",     True),   # exclude sentinel trials (acc==99)
    ("decision_rt",   "decision_rt",  False),
    ("tau",           "tau",          False),
]


# ── Cohen's d (Welch / unequal n) ─────────────────────────────────────────────
def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """
    Cohen's d with pooled SD weighted by (n-1), appropriate for unequal
    group sizes (Hedges & Olkin, 1985).

    d = (mean1 - mean2) / pooled_sd
    pooled_sd = sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    """
    n1, n2   = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return np.nan
    return (np.mean(group1) - np.mean(group2)) / pooled_sd


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    # ── Load and filter ───────────────────────────────────────────────────────
    df_full = pd.read_pickle(IN_PATH)
    df = df_full[~df_full["exclude_trial"]].copy()

    n_total   = len(df_full)
    n_valid   = len(df)
    n_flagged = n_total - n_valid
    print(f"Loaded {n_total} trials. "
          f"Using {n_valid} valid trials ({n_flagged} flagged by exclude_trial).")
    print(f"Participants: "
          f"{df[df['group']=='SSD']['participant_id'].nunique()} SSD, "
          f"{df[df['group']=='HC']['participant_id'].nunique()} HC\n")

    # ── Per-participant summaries ──────────────────────────────────────────────
    records = []

    for pid, pdata in df.groupby("participant_id"):
        row = {
            "participant_id":   pid,
            "group":            pdata["group"].iloc[0],
            "sensitivity_flag": bool(pdata["sensitivity_flag"].iloc[0]),
            "n_valid_trials":   len(pdata),
        }

        for col, label, excl_sentinel in VARIABLES:
            # For accuracy, exclude sentinel trials (accuracy == 99)
            if excl_sentinel:
                vals = pdata.loc[pdata["accuracy"] != 99, col].dropna()
            else:
                vals = pdata[col].dropna()

            row[f"{label}_mean"] = float(vals.mean()) if len(vals) > 0 else np.nan
            row[f"{label}_sd"]   = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            row[f"{label}_n"]    = len(vals)

        records.append(row)

    participant_df = pd.DataFrame(records)

    # ── Group-level summaries ─────────────────────────────────────────────────
    print("=== Group-level summaries (mean of participant means) ===\n")

    comparison_records = []

    for col, label, _ in VARIABLES:
        mean_col = f"{label}_mean"
        sd_col   = f"{label}_sd"

        ssd_means = participant_df.loc[
            participant_df["group"] == "SSD", mean_col
        ].dropna().values
        hc_means  = participant_df.loc[
            participant_df["group"] == "HC",  mean_col
        ].dropna().values

        ssd_sds = participant_df.loc[
            participant_df["group"] == "SSD", sd_col
        ].dropna().values
        hc_sds  = participant_df.loc[
            participant_df["group"] == "HC",  sd_col
        ].dropna().values

        # Welch t-test on participant means
        t_mean, p_mean = stats.ttest_ind(ssd_means, hc_means, equal_var=False)
        d_mean         = cohens_d(ssd_means, hc_means)
        df_welch_mean  = (
            (np.var(ssd_means, ddof=1)/len(ssd_means) +
             np.var(hc_means,  ddof=1)/len(hc_means))**2
            / (
                (np.var(ssd_means, ddof=1)/len(ssd_means))**2 / (len(ssd_means)-1)
                + (np.var(hc_means, ddof=1)/len(hc_means))**2 / (len(hc_means)-1)
            )
        )

        # Welch t-test on participant SDs (tests variability difference)
        t_sd, p_sd = stats.ttest_ind(ssd_sds, hc_sds, equal_var=False)
        d_sd       = cohens_d(ssd_sds, hc_sds)
        df_welch_sd = (
            (np.var(ssd_sds, ddof=1)/len(ssd_sds) +
             np.var(hc_sds,  ddof=1)/len(hc_sds))**2
            / (
                (np.var(ssd_sds, ddof=1)/len(ssd_sds))**2 / (len(ssd_sds)-1)
                + (np.var(hc_sds, ddof=1)/len(hc_sds))**2 / (len(hc_sds)-1)
            )
        )

        print(f"--- {label} ---")
        print(f"  SSD mean ± SD of means : "
              f"{np.mean(ssd_means):.3f} ± {np.std(ssd_means, ddof=1):.3f}  "
              f"(n={len(ssd_means)})")
        print(f"  HC  mean ± SD of means : "
              f"{np.mean(hc_means):.3f} ± {np.std(hc_means, ddof=1):.3f}  "
              f"(n={len(hc_means)})")
        print(f"  Welch t({df_welch_mean:.1f}) = {t_mean:.3f}, "
              f"p = {p_mean:.3f}, d = {d_mean:.3f}")
        print(f"  SSD mean ± SD of SDs   : "
              f"{np.mean(ssd_sds):.3f} ± {np.std(ssd_sds, ddof=1):.3f}")
        print(f"  HC  mean ± SD of SDs   : "
              f"{np.mean(hc_sds):.3f} ± {np.std(hc_sds, ddof=1):.3f}")
        print(f"  Welch t({df_welch_sd:.1f}) = {t_sd:.3f}, "
              f"p = {p_sd:.3f}, d = {d_sd:.3f}\n")

        comparison_records.append({
            "variable":          label,
            "comparison":        "mean",
            "SSD_mean":          round(np.mean(ssd_means), 4),
            "SSD_sd":            round(np.std(ssd_means, ddof=1), 4),
            "SSD_n":             len(ssd_means),
            "HC_mean":           round(np.mean(hc_means), 4),
            "HC_sd":             round(np.std(hc_means, ddof=1), 4),
            "HC_n":              len(hc_means),
            "t_statistic":       round(t_mean, 4),
            "df_welch":          round(df_welch_mean, 2),
            "p_value":           round(p_mean, 4),
            "cohens_d":          round(d_mean, 4),
        })
        comparison_records.append({
            "variable":          label,
            "comparison":        "SD",
            "SSD_mean":          round(np.mean(ssd_sds), 4),
            "SSD_sd":            round(np.std(ssd_sds, ddof=1), 4),
            "SSD_n":             len(ssd_sds),
            "HC_mean":           round(np.mean(hc_sds), 4),
            "HC_sd":             round(np.std(hc_sds, ddof=1), 4),
            "HC_n":              len(hc_sds),
            "t_statistic":       round(t_sd, 4),
            "df_welch":          round(df_welch_sd, 2),
            "p_value":           round(p_sd, 4),
            "cohens_d":          round(d_sd, 4),
        })

    # ── Write outputs ─────────────────────────────────────────────────────────
    participant_df.to_csv(OUT_DIR / "descriptive_stats.csv", index=False)
    print(f"Per-participant stats: {OUT_DIR / 'descriptive_stats.csv'}")

    pd.DataFrame(comparison_records).to_csv(
        OUT_DIR / "group_comparisons.csv", index=False
    )
    print(f"Group comparisons: {OUT_DIR / 'group_comparisons.csv'}")


if __name__ == "__main__":
    main()
