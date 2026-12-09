# M1-emg-kinematic-encoding

Official code for lag optimization and Poisson GLM encoding models from the paper:
**"Consistent EMG encoding during reach and grasp by neurons in motor cortex."**

Four monkeys / tasks:

| Monkey | Task | Signals |
|---|---|---|
| Pop | freeform reach-and-grasp | joint angles (JA), joint velocity (JV), EMG |
| Tot | freeform hand grasp | JA, JV, EMG |
| Arthur | center-out reach | JA, JV, EMG |
| Greyson | center-out wrist | JA, JV, EMG |

Firing is modelled with a Poisson GLM (log link, 33 ms / 30 Hz bins). Inputs enter at
their own optimal lag; encoding quality is the cross-validated, deviance-based pseudo-R².

---

## Repository layout

```
Lag_analysis/          optimal input→spike lag search
Encoding_analysis/     GLM encoding models and population-level analyses
Dispersion_analysis/   Poisson-assumption checks (Fano, φ, quasi-Poisson, COM-Poisson)
Utils/                 shared helpers (modulation selection, pseudo-R², VAF, binning)
data_recap.m           per-session data summary (duration, units, trials, EMG channels)
```

### Utils
- `Unit_Modulation_Check.m` — selects the top-N most-modulated units.
- `pseudoR2.m` — deviance-based pseudo-R².
- `compute_vaf.m` — variance-accounted-for (used for NMF/PCA rank selection).
- `bin_spikes_camera33_EMG.m` — spike/EMG binning to the 33 ms camera frame.

---

## Lag analysis
- `Lag_analysis/Best_lags_computation.m` — optimal lag between each input and the spikes.

## Encoding analysis

### Single-neuron GLM encoding
- `glm_encoding_all_monkeys.m` — unified Poisson GLM encoding, all monkeys.
- `glm_encoding_chewie_mihili.m` — encoding for the Chewie/Mihili datasets.
- `glm_encoding_revision.m` — single-pass driver computing the population-significance,
  NMF-latent and combined-kinematic analyses together.
- `singleneuron_recompute.m` — reproduces the single-neuron pipeline (top-30 units,
  Poisson GLM, 4-fold CV, Wilcoxon + rank-biserial) on the current data.
- `plot_scatter_all.m` — pooled scatter of the encoding results.

### Population-level significance
- `glm_R1a_significance.m` — per-neuron model significance. For *every* unit above the
  firing-rate threshold (whole population, not only the selected 30), fits the full Poisson
  GLM vs an intercept-only model (deviance / likelihood-ratio test), FDR-corrects across
  units, and reports the fraction significant per model and the union across models.
- `r1a_combined_figure.m` — the same significance test across all four monkeys in one
  figure + table.
- `r1a_pop_vs_top30.m` — whole population vs the top-30 selected units (do the selected 30
  reach ~100% significance?).

### Latent / population encoding
- `glm_R1b_nmf_latent.m` — NMF latent encoding. Factorizes the non-negative firing-rate
  matrix of the top-30 units, chooses rank K by reconstruction VAF, and fits the same
  encoding models to the latent components.
- `nmf_2classes_recap.m` — NMF latent encoding for two unit-selection classes (all units,
  30 fixed components / top-30, components up to ≥80% VAF).
- `pca_linear_encoding.m` — population PCA (whole population, first 30 PCs) with a linear
  encoding model (signed components → ordinary CV R²).
- `pca_top30_var80_encoding.m` — PCA on the top-30 units, components up to ≥80% VAF,
  linear encoding.

### Combined kinematics
- `glm_R2_combined_kinematic.m` — GLM using position *and* velocity together, plus a
  dimensionality-matched EMG comparison (EMG PCs matched to the combined kinematic
  dimensionality; each variable enters at its own optimal lag).

## Dispersion analysis (`Dispersion_analysis/`)

Checks on the Poisson assumption (variance = mean) of the encoding GLM. All statistics are
computed on **integer spike counts** in the 33 ms modelling bin (never on firing rates —
rates would inflate the dispersion by 1/Δt).

- `disp_core.m` — Fano factor (marginal and windowed-2 s, to separate true spiking
  variability from slow rate drift) and the conditional (Pearson) dispersion φ =
  mean of (y−μ̂)²/μ̂ on the GLM residuals, which tests variance = mean *conditional on the
  model's predicted rate*. Also applies the quasi-Poisson correction (rescale SE by √φ,
  divide the test statistic by φ) and reports how the significant fractions change.
- `disp_compoisson.m` — COM-Poisson sensitivity check (Conway-Maxwell-Poisson, one extra
  dispersion parameter ν handling both over- and under-dispersion). Refits the encoding
  models on equal-complexity inputs (4 PCs) by MLE and checks whether the within-neuron
  winning input is unchanged relative to Poisson.

---

> **Note on paths.** The scripts use absolute `C:\Users\...` paths to the local `_proc.mat`
> data and output folders; edit the `base`/`outdir`/session paths at the top of each script
> to run them on another machine. The raw data are not included in this repository.
