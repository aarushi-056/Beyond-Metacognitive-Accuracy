"""
01_load.py
----------
Load the Faivre et al. (2021) / Rouy et al. (2023) behavioural dataset and
produce a clean flat dataframe with one row per trial.

Source columns and their meaning:
    signal  : staircase dispersion (angular variance of dot directions;
              lower = stronger directional evidence; Faivre et al., 2021)
    cor     : accuracy (1 = correct, 0 = incorrect, 99 = unknown sentinel)
    rt      : decision RT in seconds (stimulus onset to movement onset),
              computed upstream using the 20%-of-peak-velocity rule on
              frame-by-frame mouse trajectories (Faivre et al., 2021)
    click   : response choice (1 or 2)
    conf    : confidence, rescaled to [0, 1] in source export
              (original VAS: 0 = sure incorrect, 1 = sure correct)
    rt2     : tau in seconds (movement onset to click; reach duration),
              computed upstream alongside rt
    stim    : stimulus direction ('left' or 'right')
    group   : 'Control' or 'Schizophrenia'
    suj     : participant ID (anonymised hash)
    trial   : trial number within participant session
    X       : frame-by-frame horizontal mouse position (pixels)
    Y       : frame-by-frame vertical mouse position (pixels)

Accuracy sentinel value
-----------------------
13 trials across 5 SSD participants have accuracy == 99. This is a sentinel
code used by Faivre's group to mark trials where accuracy cannot be determined
(e.g. ambiguous response or staircase initialisation edge cases). These trials
retain valid confidence ratings and are not excluded from confidence modelling.
They are flagged in 02_preprocess.py as exclude_accuracy_unknown for analyses
that require known accuracy (e.g. metacognitive sensitivity calculations).

Note: frame timestamps are absent from this export. rt and rt2 are the
authoritative timing variables. Velocity recomputation is not possible.

Participant inclusion
-------------------------------------------------------------
Source sample post Faivre et al. (2021) exclusions: 20 SSD, 21 HC.

  EXCLUDED:  98e317e5  (SSD, 120/300 trials, 40% completion)
             Reason: estimated post-burn-in trial count < 100, insufficient
             for stable HDDM parameter estimation (Wiecki et al., 2013).
             Cause of early termination not documented in source repository.

  RETAINED:  5d74283a  (SSD, 240/300 trials, 80% completion)
             Flagged for sensitivity analysis: all primary group comparisons
             repeated with this participant removed (Appendix).

Final analysed sample: 19 SSD, 21 HC (N = 40, ~11,940 trials).

Outputs
-------
  data/raw.pkl          : full dataframe including X/Y arrays
  data/raw_flat.csv     : same without X/Y columns (for inspection)

------------------------------------------------------------------
import json        # to read the trajectory files 
import numpy as np # to turn trajectory lists into arrays 
import pandas as pd # for tabular datafram
from pathlib import Path # for filesystem paths 

# ── Configuration defines three input file locations and output directory─────────────
SCALARS_PATH = Path("data/raw_scalars.csv")
TRAJ_X_PATH  = Path("data/traj_x.json")
TRAJ_Y_PATH  = Path("data/traj_y.json")
OUT_DIR      = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Exclusion criteria---dictionary mapping participant ID and reason for exclusion 
EXCLUDE_PARTICIPANTS = {
    "98e317e5": "SSD, 120/300 trials — post-burn-in count < 100, "
                "insufficient for HDDM estimation (Wiecki et al., 2013)",
}

SENSITIVITY_FLAG_PARTICIPANTS = {
    "5d74283a": "SSD, 240/300 trials — incomplete session, cause unknown",
} #flagged trials as mentioned in Faivre dataset originally 

EXPECTED_SSD = 19 #expected sample size so it can be used later
EXPECTED_HC  = 21

# ── Column rename map: source names → canonical pipeline names ────────────────
RENAME = {
    "suj":    "participant_id",
    "group":  "group",
    "trial":  "trial_number",
    "click":  "choice",
    "stim":   "stim_direction",
    "cor":    "accuracy",
    "rt":     "decision_rt",
    "rt2":    "tau",
    "conf":   "confidence_01",
    "signal": "staircase_dispersion",
}

GROUP_MAP = {
    "Control":       "HC",
    "Schizophrenia": "SSD",
} #to improve readability in the code later both for readers and model itself 


def main():
    # ── Check input files exist ───────────────────────────────────────────────
    for path in [SCALARS_PATH, TRAJ_X_PATH, TRAJ_Y_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run convert_rds.R first."
            )

    # ── Load scalar columns - reads trial level scalar CSV into a dataframe then prints sanity summary
    print(f"Loading {SCALARS_PATH} ...")
    df = pd.read_csv(SCALARS_PATH)
    print(f"  {len(df)} rows, {df['suj'].nunique()} participants.")

    # ── Load trajectory arrays ────────────────────────────────────────────────
    print("Loading trajectory arrays ...") 
    with open(TRAJ_X_PATH) as f:
        traj_x_raw = json.load(f)
    with open(TRAJ_Y_PATH) as f:
        traj_y_raw = json.load(f)
    #loads the two JSON files, each is presumably a list of lists - one sub list of mouse position values per trial
    if len(traj_x_raw) != len(df) or len(traj_y_raw) != len(df):
        raise ValueError(
            f"Row count mismatch: scalars={len(df)}, "
            f"traj_x={len(traj_x_raw)}, traj_y={len(traj_y_raw)}"
        )    
    #verifies the trajectory arrays have exactly one entry per trial in the scalar dataframe 

    df["traj_x"] = [np.array(x, dtype=float) for x in traj_x_raw]
    df["traj_y"] = [np.array(y, dtype=float) for y in traj_y_raw]
    #converts each trials raw list of positions into a NumPy float array-> then stores these arrays as 
    #new "list-like" columns in the dataframe

    # ── Rename and recode ─────────────────────────────────────────────────────
    df = df.rename(columns=RENAME)
    df["group"] = df["group"].map(GROUP_MAP) 
    #applies the rename map from earlier

    unexpected = set(df["group"].dropna().unique()) - {"SSD", "HC"}
    if unexpected:
        raise ValueError(f"Unexpected group labels: {unexpected}")
    #checks only "SSD" and "HC" remain. 

    # ── Apply participant exclusion ───────────────────────────────
    print("\nApplying precommitted participant exclusions:")
    for pid, reason in EXCLUDE_PARTICIPANTS.items():
        n_rows = (df["participant_id"] == pid).sum()
        if n_rows == 0:
            print(f"  WARNING: {pid} not found in data.")
        else:
            df = df[df["participant_id"] != pid].copy()
            print(f"  EXCLUDED {pid}: {reason} ({n_rows} trials removed)")

    # ── Sensitivity flag ──────────────────────────────────────────────────────
    df["sensitivity_flag"] = False
    for pid, reason in SENSITIVITY_FLAG_PARTICIPANTS.items():
        if pid in df["participant_id"].values:
            df.loc[df["participant_id"] == pid, "sensitivity_flag"] = True
            n = (df["participant_id"] == pid).sum()
            print(f"  FLAGGED  {pid}: {reason} ({n} trials, retained)")
        else:
            print(f"  WARNING: {pid} not found for sensitivity flag.")
		#adds a new boolean column defaulting to False for everyone, then sets to True for flagged participants. 

    # ── Verify final sample ───────────────────────────────────────────────────
    n_ssd = df[df["group"] == "SSD"]["participant_id"].nunique()
    n_hc  = df[df["group"] == "HC"]["participant_id"].nunique()
    print(f"\nFinal sample: {n_ssd} SSD, {n_hc} HC "
          f"(N = {n_ssd + n_hc}, {len(df)} trials)")

    if n_ssd != EXPECTED_SSD or n_hc != EXPECTED_HC:
        raise ValueError(
            f"Sample mismatch. Expected SSD={EXPECTED_SSD}, HC={EXPECTED_HC}. "
            f"Got SSD={n_ssd}, HC={n_hc}."
        )
		#counts unique participants remaining in each group, prints summary- guardrail against silent sample drift 
    # ── Trial counts ──────────────────────────────────────────────────────────
    counts = df.groupby(
        ["participant_id", "group"], sort=False
    ).size().reset_index(name="n_trials")
    print("\nTrials per participant:")
    print(counts.to_string(index=False))
		#groups participant by group, counts trials per participant and prints a table
    # ── Data integrity checks ─────────────────────────────────────────────────
    print("\nData integrity checks:")
    print(f"  confidence_01 outside [0,1] : "
          f"{((df['confidence_01'] < 0) | (df['confidence_01'] > 1)).sum()}")
    print(f"  decision_rt <= 0            : "
          f"{(df['decision_rt'] <= 0).sum()}")
    print(f"  tau < 0                     : "
          f"{(df['tau'] < 0).sum()}")
	# prints counts of implausible values: confidence ratings outside the valid [0,1] range, non-positive decision RTs and negative reach durations. 
    # accuracy == 99 is a sentinel for unknown accuracy (not a data error)
    acc_sentinel = (df["accuracy"] == 99).sum()
    acc_other    = (~df["accuracy"].isin([0, 1, 99])).sum()
    print(f"  accuracy == 99 (sentinel)   : {acc_sentinel}  "
          f"(flagged in preprocess; not excluded from confidence modelling)")
    print(f"  accuracy other invalid      : {acc_other}")
	#separately accounts for any invalid accuracy value 
    scalar_cols = [c for c in df.columns if c not in ("traj_x", "traj_y")]
    nan_counts  = df[scalar_cols].isna().sum()
    if nan_counts.any():
        print(f"\n  NaN counts:\n{nan_counts[nan_counts > 0].to_string()}")
    else:
        print("  No NaN values in scalar columns.")
	#builds a list of all columns excepts the two array columns, counts missing values in each of those and prints only columns with at least one NaN. 
	
    # ── Write outputs ─────────────────────────────────────────────────────────
    out_pkl = OUT_DIR / "raw.pkl"
    df.to_pickle(out_pkl)
    print(f"\nOutput: {out_pkl}")

    df[scalar_cols].to_csv(OUT_DIR / "raw_flat.csv", index=False)
    print(f"Flat CSV: {OUT_DIR / 'raw_flat.csv'}")
#saves full dataframe as a pickle file- pickle is needed because CSV cant represent array-valued cells. 

if __name__ == "__main__":
    main()
