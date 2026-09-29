# Confidence Updating Dynamics in Schizophrenia Spectrum Disorder

A two-stage computational analysis of trial-level confidence in a visual motion discrimination task, comparing healthy controls (HC) and individuals with schizophrenia spectrum disorder (SSD).

Based on the MSc dissertation *"Beyond Metacognitive Accuracy: A Computational Account of Confidence Updating Dynamics in Schizophrenia"* (MSc Cognitive and Computational Neuroscience, University of Sheffield, 2026). Author: Aarushi Basu. Supervisors: Hazem Toutounji, Alekhya Mandali.

## Question

Faivre et al. (2021) found no group-level difference in metacognitive efficiency between HC and SSD once task accuracy was controlled. This project asks whether that null result hides differences in how confidence is generated and used at the trial level using a 2DSD model. 

## Approach

Two models are fitted to the same behavioural data.

| Stage | Model | Question | Software |
| --- | --- | --- | --- |
| 1 | Hierarchical drift diffusion model (HDDM) | Does previous-trial confidence change drift rate (`v`) or boundary separation (`a`) on the next trial, and does this differ by group? | HDDM (Wiecki et al., 2013), run in Docker |
| 2 | Two-stage dynamic signal detection (2DSD), adapted to continuous confidence | Does the rate of post-decisional evidence accumulation (`δ`) differ by group? | PyMC, NUTS sampler |

### Stage 1: HDDM

Four models of increasing complexity, compared by DIC. Non-decision time `t` is held constant. Previous confidence is split at each participant's own median (ties go to "high"), because the HDDM `depends_on` mechanism needs discrete predictors.

| Model | `v` | `a` |
| --- | --- | --- |
| 1 | group | constant |
| 2 | group | previous confidence |
| 3 | group | group × previous confidence |
| 4 | group × previous confidence | group × previous confidence |

### Stage 2: 2DSD with continuous confidence

Two changes to the original model (Pleskac & Busemeyer, 2010):

1. **Observed accumulation time.** `τ` is the measured interval from movement onset to the response, not a free parameter.
2. **Continuous confidence.** The discrete confidence criteria are replaced by a probit mapping from latent evidence to a 0–1 confidence value, with Gaussian observation noise.

```
μ_L,i  = θ + δ_g · τ_i                 # mean latent evidence, group-specific drift δ_g
L_i    = μ_L,i + sqrt(τ_i) · z_i       # z_i ~ N(0, 1), non-centred; σ fixed at 1
μ_c,i  = Φ(L_i)                        # probit link to (0, 1)
c_i   ~ N(μ_c,i, σ_c)                  # observed confidence
```

Priors: `θ ~ HalfNormal`, `δ_g ~ N(0, 1)`, `σ_c ~ HalfNormal(0.5)`. Confidence is clipped to `[1e-5, 1 − 1e-5]` before fitting.

Sampling: NUTS, 4 chains, 2,000 tuning + 5,000 posterior draws, `target_accept = 0.95`. Diagnostics: trace plots, R̂, ESS.

## Data

Secondary analysis of the open dataset from Faivre et al. (2021), hosted on OpenNeuro. <!-- TODO: add OpenNeuro accession ID / link -->

- 21 HC and 19 SSD participants, about 300 trials each (one SSD participant has 240).
- Random dot kinematogram, left/right judgement, then a 0–100 visual analogue confidence rating.
- 1-up/2-down staircase on stimulus dispersion (2° steps), targeting about 71% accuracy. The staircase tracks accuracy only, not confidence.
- Preprocessing: movement onset is the first sample where mouse velocity exceeds 20% of the trial's peak velocity. Trials with missing confidence or implausible RT/reach duration are removed per participant. Retention is 83.3–99.7% per participant (Appendix Table A1).

No participant-identifiable data are included in this repository. <!-- TODO: confirm; do not commit raw data if the dataset licence forbids redistribution -->

## Results

### Stage 1 (HDDM)

Model 4 has the lowest DIC.

| Model | DIC | ΔDIC |
| --- | --- | --- |
| 1 | 45549.97 | 1552.88 |
| 2 | 45416.16 | 19.07 |
| 3 | 45415.42 | 18.33 |
| 4 | 45397.09 | 0.00 |

Posterior mean boundary separation `a`:

| Group | Previous confidence | `a` |
| --- | --- | --- |
| HC | High | 2.229 |
| HC | Low | 2.333 |
| SSD | High | 2.484 |
| SSD | Low | 2.624 |

- `a` is higher in SSD in both conditions, and higher after low previous confidence in both groups.
- The group × previous-confidence interaction on `v` is not supported: posterior mean 0.084, 95% CI [−0.136, 0.302], P(interaction > 0) = 0.77.
- Letting `t` vary by group did not improve fit (HC 1.348 s, SSD 1.345 s).
- Posterior correlation between `a` and `v` is near zero in all four conditions.

### Stage 2 (2DSD)

| Parameter | Mean | SD | 89% ETI |
| --- | --- | --- | --- |
| `θ` (initial evidence) | 0.424 | 0.021 | [0.390, 0.460] |
| `δ_HC` | 0.245 | 0.0175 | [0.220, 0.270] |
| `δ_SSD` | 0.198 | 0.0164 | [0.170, 0.220] |
| `σ_c` (confidence noise) | 0.0928 | 0.0024 | [0.089, 0.097] |

- `δ` is positive in both groups, so evidence continues to accumulate after the initial decision.
- `δ_SSD` is 0.047 lower than `δ_HC`, about 19% lower in relative terms.
- The two 89% intervals touch at 0.220. The planned contrast `Δδ = δ_SSD − δ_HC` and `P(δ_SSD > δ_HC)` are specified in the methods but not reported in the results. <!-- TODO: compute and add from the posterior samples -->
- R̂ ≈ 1.01. Bulk ESS 473–840, tail ESS 1,021–1,773.

## Limitations

- Small sample (21 HC, 19 SSD). Estimates are preliminary.
- No clinical or demographic covariates in the group comparison (symptom severity, illness duration, medication).
- The adaptive staircase makes stimulus strength depend on behavioural history, which limits interpretation of drift rate `v`.
- The 2DSD fit is one account of confidence. Alternatives (pre-decisional evidence, confidence history, different criteria) are not compared, and no parameter recovery was run.

## Reproducing the analysis



```
# environment setup (Docker image for HDDM, conda/pip env for PyMC)
# data download
# preprocessing
# Stage 1 HDDM
# Stage 2 2DSD
```

## Key references

- Pleskac, T. J., & Busemeyer, J. R. (2010). Two-stage dynamic signal detection: A theory of choice, decision time, and confidence. *Psychological Review, 117*(3), 864–901. https://doi.org/10.1037/a0019737
- Wiecki, T. V., Sofer, I., & Frank, M. J. (2013). HDDM: Hierarchical Bayesian estimation of the drift-diffusion model in Python. *Frontiers in Neuroinformatics, 7*. https://doi.org/10.3389/fninf.2013.00014
- Faivre, N., Roger, M., Pereira, M., de Gardelle, V., Vergnaud, J.-C., Passerieux, C., & Roux, P. (2021). Confidence in visual motion discrimination is preserved in individuals with schizophrenia. *Journal of Psychiatry and Neuroscience, 46*(1), E65–E73. https://doi.org/10.1503/jpn.200022
- Desender, K., Boldt, A., Verguts, T., & Donner, T. H. (2019). Confidence predicts speed-accuracy tradeoff for subsequent decisions. *eLife, 8*. https://doi.org/10.7554/elife.43499
- Rouy, M., Pereira, M., Saliou, P., et al. (2023). Confidence in visual detection, familiarity and recollection judgments is preserved in schizophrenia spectrum disorder. *Schizophrenia, 9*(1). https://doi.org/10.1038/s41537-023-00387-
- Zheng, Y., Wang, L., Gerlofs, D. J., et al. (2021). Atypical meta-memory evaluation strategy in schizophrenia patients. *Schizophrenia Research: Cognition, 27*, 100220. https://doi.org/10.1016/j.scog.2021.100220

The full reference list is in the dissertation.

## Citation

