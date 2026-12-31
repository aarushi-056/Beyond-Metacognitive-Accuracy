
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import median_abs_deviation #builds per participant outlier fences

# ── Configuration ─────────────────────────────────────────────────────────────
IN_PATH  = Path("data/raw.pkl")#uses pickle computed in load as input
OUT_DIR  = Path("data")

# Hard RT limits — outer bounds from Rouy et al. (2023).
# Per-participant MAD fence is tightened inside these.
RT_HARD_MIN  = 0.100   # seconds
RT_HARD_MAX  = 6.000   # seconds

# Hard tau limits — no published standard for this specific measure.
# Inspect empirical tau distribution before treating ceiling as final.
# Note: observed tau max in source data is ~29s; hard ceiling at 10s will
# catch extreme outliers. Adjust TAU_HARD_MAX if inspection warrants it.
TAU_HARD_MIN = 0.050   # seconds
TAU_HARD_MAX = 10.000  # seconds

# MAD - median absolute deviation. fence multiplier. k=3 recommended for psychological RT data
# (Leys et al., 2013): retains ~99.3% of data under normality.
MAD_K = 2.5

# Minimum valid trials needed to estimate a per-participant fence.
# Below this, fence collapses to hard limits only.
MIN_TRIALS_FOR_FENCE = 10 #citation?


# ── Log-MAD fence ─────────────────────────────────────────────────────────────
def compute_log_mad_fence(values: pd.Series,
                          hard_min: float,
                          hard_max: float,
                          k: float = MAD_K,
                          min_n: int = MIN_TRIALS_FOR_FENCE
                          ) -> tuple[float, float]:
   #defines a resusable function that takes a series of values plus hard bounds and returns a tuple
   #-  defining the acceptable range per participant. 
    """
    Per-participant outlier fence using MAD on log-transformed values,
    intersected with hard outer limits.

    Log-transform: RT distributions are right-skewed; working in log space
    makes the distribution more symmetric before applying a symmetric MAD
    fence (Ratcliff, 1993). Returns fence on original (non-log) scale.

    scale='normal' normalises MAD to be a consistent estimator of sigma
    under normality (divides by 0.6745), matching Leys et al. (2013).

    If fewer than min_n valid observations exist, returns hard limits only.
    """
    valid = values.dropna()
    valid = valid[valid > 0].astype(float)

    if len(valid) < min_n:
        return float(hard_min), float(hard_max)

    log_vals = np.log(valid.values)
    med      = float(np.median(log_vals))
    mad      = float(median_abs_deviation(log_vals, scale="normal"))

    lo = float(np.exp(med - k * mad))
    hi = float(np.exp(med + k * mad))

    # Intersect: fence cannot be looser than hard outer limits
    return max(lo, hard_min), min(hi, hard_max)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_pickle(IN_PATH)
    print(f"Loaded {len(df)} trials, "
          f"{df['participant_id'].nunique()} participants.")

    # ── Step 1: missing confidence flag ───────────────────────────────────────
    # confidence_01 is already 0–1 from source; flag anything outside that
    # or NaN. Sub-0.5 values are valid and must not be flagged.
    df["exclude_missing_confidence"] = (
        df["confidence_01"].isna()
        | (df["confidence_01"] < 0)
        | (df["confidence_01"] > 1)
    )

    # ── Step 2: per-participant log-MAD fences ────────────────────────────────
    print("Computing per-participant log-MAD RT and tau fences ...")

    df["rt_fence_lo"]  = np.nan
    df["rt_fence_hi"]  = np.nan
    df["tau_fence_lo"] = np.nan
    df["tau_fence_hi"] = np.nan
    df["exclude_implausible_rt"]  = False
    df["exclude_implausible_tau"] = False

    exclusion_records = []

    for pid, pdata in df.groupby("participant_id", sort=False):
        idx = pdata.index

        rt_lo, rt_hi = compute_log_mad_fence(
            pdata["decision_rt"],
            hard_min=RT_HARD_MIN,
            hard_max=RT_HARD_MAX,
        )
        tau_lo, tau_hi = compute_log_mad_fence(
            pdata["tau"],
            hard_min=TAU_HARD_MIN,
            hard_max=TAU_HARD_MAX,
        )

        rt_bad = (
            pdata["decision_rt"].notna()
            & (
                (pdata["decision_rt"] < rt_lo)
                | (pdata["decision_rt"] > rt_hi)
            )
        )
        tau_bad = (
            pdata["tau"].notna()
            & (
                (pdata["tau"] < tau_lo)
                | (pdata["tau"] > tau_hi)
            )
        )

        df.loc[idx, "rt_fence_lo"]  = rt_lo
        df.loc[idx, "rt_fence_hi"]  = rt_hi
        df.loc[idx, "tau_fence_lo"] = tau_lo
        df.loc[idx, "tau_fence_hi"] = tau_hi
        df.loc[idx, "exclude_implausible_rt"]  = rt_bad.values
        df.loc[idx, "exclude_implausible_tau"] = tau_bad.values

        # Per-participant exclusion counts for log
        n_conf = int((
            pdata["confidence_01"].isna()
            | (pdata["confidence_01"] < 0)
            | (pdata["confidence_01"] > 1)
        ).sum())

        n_any = int((
            pdata["confidence_01"].isna()
            | (pdata["confidence_01"] < 0)
            | (pdata["confidence_01"] > 1)
            | rt_bad
            | tau_bad
        ).sum())

        exclusion_records.append({
            "participant_id":      pid,
            "group":               pdata["group"].iloc[0],
            "sensitivity_flag":    bool(pdata["sensitivity_flag"].iloc[0]),
            "n_trials_total":      len(pdata),
            # Fence parameters (seconds)
            "rt_fence_lo_s":       round(rt_lo,  4),
            "rt_fence_hi_s":       round(rt_hi,  4),
            "tau_fence_lo_s":      round(tau_lo, 4),
            "tau_fence_hi_s":      round(tau_hi, 4),
            "mad_k":               MAD_K,
            "rt_hard_min_s":       RT_HARD_MIN,
            "rt_hard_max_s":       RT_HARD_MAX,
            "tau_hard_min_s":      TAU_HARD_MIN,
            "tau_hard_max_s":      TAU_HARD_MAX,
            # Flag counts
            "n_excl_confidence":   n_conf,
            "n_excl_rt":           int(rt_bad.sum()),
            "n_excl_tau":          int(tau_bad.sum()),
            "n_excl_any":          n_any,
            "n_trials_retained":   len(pdata) - n_any,
        })

    # ── Step 3: composite exclusion flag ──────────────────────────────────────
    df["exclude_trial"] = (
        df["exclude_missing_confidence"]
        | df["exclude_implausible_rt"]
        | df["exclude_implausible_tau"]
    )

    # ── Step 4: console summary ───────────────────────────────────────────────
    n = len(df)
    print(f"\nExclusion flag summary (flags only — all {n} rows retained):")
    print(f"  exclude_missing_confidence : "
          f"{df['exclude_missing_confidence'].sum():>5} / {n}")
    print(f"  exclude_implausible_rt     : "
          f"{df['exclude_implausible_rt'].sum():>5} / {n}")
    print(f"  exclude_implausible_tau    : "
          f"{df['exclude_implausible_tau'].sum():>5} / {n}")
    print(f"  exclude_trial (any)        : "
          f"{df['exclude_trial'].sum():>5} / {n}")

    pct = 100 * df["exclude_trial"].mean()
    if pct > 15:
        print(
            f"\n  WARNING: {pct:.1f}% of trials flagged. Inspect "
            f"exclusion_log.csv. Check whether TAU_HARD_MAX is appropriate "
            f"given observed tau max of ~29s in source data."
        )

    # ── Step 5: write outputs ─────────────────────────────────────────────────
    out_pkl = OUT_DIR / "preprocessed.pkl"
    df.to_pickle(out_pkl)
    print(f"\nPreprocessed data: {out_pkl}")

    array_cols = ["traj_x", "traj_y"]
    flat_cols  = [c for c in df.columns if c not in array_cols]
    df[flat_cols].to_csv(OUT_DIR / "preprocessed_flat.csv", index=False)
    print(f"Flat CSV: {OUT_DIR / 'preprocessed_flat.csv'}")

    pd.DataFrame(exclusion_records).to_csv(
        OUT_DIR / "exclusion_log.csv", index=False
    )
    print(f"Exclusion log: {OUT_DIR / 'exclusion_log.csv'}")


if __name__ == "__main__":
    main()
