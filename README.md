# M1-emg-kinematic-encoding

Official code for lag optimization, Poisson GLM encoding models and impulse-response
function (IRF) analyses from the paper:
**"Consistent EMG encoding during reach and grasp by neurons in motor cortex."**

Six monkeys / tasks (paper abbreviations in brackets):

| Monkey | Task | Signals |
|---|---|---|
| Pop (PO) | freeform reach-and-grasp | joint angles (JA), joint velocity (JV), EMG |
| Tot (TO) | freeform hand grasp | JA, JV, EMG |
| Arthur (AR) | center-out reach | JA, JV, EMG |
| Greyson (GR) | center-out wrist | JA, JV, EMG |
| Chewie (CH) | center-out reach | hand position and velocity (no EMG) |
| Mihili (MH) | random-target reach | hand position and velocity (no EMG) |

Firing is modelled with a Poisson GLM (log link, 33 ms / 30 Hz bins). Inputs enter at
their own optimal lag; encoding quality is the cross-validated, deviance-based pseudo-R².

---

## Reproducing the figures

### Prerequisites
- MATLAB R2018b or later with the Statistics and Machine Learning Toolbox. The
  Optimization Toolbox is needed only by `Dispersion_analysis/disp_compoisson.m`, which
  is not part of any figure.
- Python 3.10 or later with numpy, scipy, pandas and matplotlib, for Figures 6–7,
  Extended Data Figures 5–7 and Extended Data Table 3:
  `pip install -r IRF_analysis/direction_reanalysis/requirements.txt`
- The data, which are **not included** in this repository: the preprocessed `_proc.mat`
  file of each session (MATLAB analyses) and the 11 `<session>_Combined.csv` files with
  EMG and kinematics at 30 Hz (IRF analyses).

### Setup
Write the data folders in [`paths.txt`](paths.txt); it lists the files each folder must
contain. All scripts and drivers read their folders from this file (`paths_config.m` in
MATLAB, `irf_drivers.py` in Python). The MATLAB results and figures, and Figure 6a, are
written to the `output` folder of `paths.txt` (default `output/`); the other IRF results
and figures go to `IRF_analysis/direction_reanalysis/results` and `/figures`.

### Running
- **MATLAB**: change to the repository root and type the driver name, e.g.
  `fig5_encoding_accuracy`. A driver runs its analysis scripts through `run_script.m`,
  which sets the monkey, runs the script from the output folder, and saves what the script
  prints to `<script>_<monkey>.log` there. The drivers refit every GLM, which takes long
  for the lag search of Figure 4 (one fit per lag, input, fold and neuron).
- **Python**: `python fig7_alpha_by_task.py`, from any folder. A driver runs only the IRF
  steps its figure needs and reuses results that already exist (`--recompute` reruns
  them). All IRF steps and figures at once (about 10 min):
  `python IRF_analysis/direction_reanalysis/run_all.py --paper-only --data-dir <IRF_data folder>`.

| Paper item | Driver | Analysis code | Main outputs |
|---|---|---|---|
| Figure 1 (schematic of the three tasks) | — | not made with code | |
| Figure 2 (example recording, TO) | — | not in this repository | |
| Figure 3 (example firing-rate predictions) | — | not in this repository | |
| Figure 4 | `fig4_optimal_lags.m` | `Lag_analysis/Best_lags_computation.m` | `<monkey>_best_lag_histograms.pdf`, lag modes in the logs |
| Figure 5 | `fig5_encoding_accuracy.m` | `glm_encoding_all_monkeys.m`, `plot_scatter_all.m`, `singleneuron_recompute.m` | `scatter_grid_3x3.pdf`, `SingleNeuron_recompute_results.txt` (statistics) |
| Figure 6a | `fig6a_synthetic_irfs.py` | `IRF_analysis/generate_synthetic_dataset.py` | `fig6a_<mix>_<n>.pdf` |
| Figure 6b–f | `fig6bf_example_irfs.py` | `run_direction_analysis.py`, `run_irf_segments.py`, `make_figures.py` | `irf_examples_fig6.pdf` |
| Figure 7 | `fig7_alpha_by_task.py` | as above, plus `run_cv_vaf.py`, `run_checks.py segalpha` | `alpha_by_task_fixed_band.pdf` |
| Extended Data Figure 1 | `ed_fig1_significant_fits.m` | `r1a_pop_vs_top30.m` | `R1a_pop_vs_top30.svg`, `R1a_pop_vs_top30_results.txt` |
| Extended Data Figure 2 | `ed_fig2_chewie_mihili.m` | `glm_encoding_chewie_mihili.m`, `plot_scatter_all.m` | `scatter_chewie_mihili_CO.pdf` |
| Extended Data Figure 3 (PO without forearm restraint) | — | not in this repository | |
| Extended Data Figure 4 | `ed_fig4_combined_kinematics.m` | `glm_R2_combined_kinematic.m` | `<monkey>_R2_combined_kinematic.svg` |
| Extended Data Figure 5 | `ed_fig5_irf_quality.py` | `run_irf_segments.py` | `ed_fig5_irf_quality.pdf` |
| Extended Data Figure 6 | `ed_fig6_direction_reach_grasp.py` | `run_direction_analysis.py` | `arm_grasp_split_IRFs.pdf` |
| Extended Data Figure 7 | `ed_fig7_direction_wrist.py` | `run_direction_analysis.py` | `wrist_split_IRFs.pdf` |
| Extended Data Tables 1–2 | `ed_tables1_2_data_recap.m` | `data_recap.m` | `data_recap_output/*.csv`: durations, EMG channels, units, movements (implant sites and muscle names are not computed) |
| Extended Data Table 3, IRF numbers in the Results | `ed_table3_direction_tests.py` | `paper_numbers.py`, after the IRF steps above and `run_checks.py tau` | `extended_data_table3.csv`, `paper_numbers.txt` |
| Extended Data Table 4 (model inputs) | — | inputs are built in the `build_covariates` functions of the encoding scripts | |
| Conditional dispersion φ in the Results | `text_conditional_dispersion.m` | `Dispersion_analysis/disp_core.m` | `Dispersion_core_results.txt` |
| Supplementary Equations 1–2 | — | derivations, no code | |

The scripts in `Encoding_analysis/` and `Dispersion_analysis/` that no driver uses are
additional analyses from the revision that are not shown in the paper (marked below).

### Notes
- Results differ slightly from run to run: the cross-validation folds (`cvpartition`) and
  NMF are random and no seed is set.
- Greyson session 20191218 is limited to 100–800 s (its FCR signal changes at 100 s) by
  `singleneuron_recompute.m` (Figure 5 statistics), `glm_R2_combined_kinematic.m`
  (Extended Data Figure 4), `disp_core.m`, `disp_compoisson.m`, `glm_R1a_significance.m`,
  `glm_R1b_nmf_latent.m` and the IRF code, but not by `Best_lags_computation.m`
  (Figure 4), `glm_encoding_all_monkeys.m` (Figure 5 scatter plots), `r1a_pop_vs_top30.m`
  (Extended Data Figure 1) or the remaining scripts.
- The MATLAB drivers produce the panels; the published figures were assembled and styled
  afterwards. `Best_lags_computation.m` makes one figure per monkey, and
  `plot_scatter_all.m` orders the Figure 5 rows arm, wrist, hand, with common axes and
  without significance marks (these come from `singleneuron_recompute.m`).
- Figure 6a: `generate_synthetic_dataset.py` does not low-pass the output at 4 Hz as
  described in the Results, its integrator is leaky (time constant 2 s), and its output
  noise is uniform with 1/3 of the output variance.
- `IRF_analysis/` is a copy of the paper's IRF code: `my_signals_toolbox.py`,
  `generate_synthetic_dataset.py` and `direction_reanalysis/`, which is described in
  detail in its own [README](IRF_analysis/direction_reanalysis/README.md) (the parent
  folder it calls `FreeGraspIRFs-main` is `IRF_analysis/` here). Without the `IRF_data`
  entry of `paths.txt`, it reads the data from `IRF_analysis/direction_reanalysis/data`.
- To run an analysis script without a driver, add the repository root and `Utils` to the
  MATLAB path. The scripts with a `monkey` setting use a `monkey` variable from the
  workspace if one exists, and otherwise the default written in the script.

---

## Repository layout

```
fig*.m, ed_*.m, text_*.m   MATLAB figure drivers (table above)
fig*.py, ed_*.py           Python figure drivers; irf_drivers.py holds their shared code
paths.txt                  data and output folders (edit this file)
paths_config.m             reads paths.txt for the MATLAB scripts
run_script.m               runs one analysis script for a driver
Lag_analysis/          optimal input→spike lag search
Encoding_analysis/     GLM encoding models and population-level analyses
Dispersion_analysis/   Poisson-assumption checks (Fano, φ, quasi-Poisson, COM-Poisson)
IRF_analysis/          impulse-response functions between EMG and kinematics (Python)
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
- `Lag_analysis/Best_lags_computation.m` — optimal lag between each input and the spikes
  (Figure 4).

## Encoding analysis

### Single-neuron GLM encoding
- `glm_encoding_all_monkeys.m` — unified Poisson GLM encoding, all monkeys (Figure 5).
- `glm_encoding_chewie_mihili.m` — encoding for the Chewie/Mihili datasets (Extended Data
  Figure 2).
- `glm_encoding_revision.m` — single-pass driver computing the population-significance,
  NMF-latent and combined-kinematic analyses together (revision only).
- `singleneuron_recompute.m` — reproduces the single-neuron pipeline (top-30 units,
  Poisson GLM, 4-fold CV, Wilcoxon + rank-biserial) on the current data (Figure 5
  statistics).
- `plot_scatter_all.m` — pooled scatter of the encoding results (Figure 5 and Extended
  Data Figure 2).

### Population-level significance
- `glm_R1a_significance.m` — per-neuron model significance. For *every* unit above the
  firing-rate threshold (whole population, not only the selected 30), fits the full Poisson
  GLM vs an intercept-only model (deviance / likelihood-ratio test), FDR-corrects across
  units, and reports the fraction significant per model and the union across models
  (revision only).
- `r1a_combined_figure.m` — the same significance test across all four monkeys in one
  figure + table (revision only).
- `r1a_pop_vs_top30.m` — whole population vs the top-30 selected units (do the selected 30
  reach ~100% significance?) (Extended Data Figure 1).

### Latent / population encoding (revision only)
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
  dimensionality; each variable enters at its own optimal lag) (Extended Data Figure 4).

## Dispersion analysis (`Dispersion_analysis/`)

Checks on the Poisson assumption (variance = mean) of the encoding GLM. All statistics are
computed on **integer spike counts** in the 33 ms modelling bin (never on firing rates —
rates would inflate the dispersion by 1/Δt).

- `disp_core.m` — Fano factor (marginal and windowed-2 s, to separate true spiking
  variability from slow rate drift) and the conditional (Pearson) dispersion φ =
  mean of (y−μ̂)²/μ̂ on the GLM residuals, which tests variance = mean *conditional on the
  model's predicted rate*. Also applies the quasi-Poisson correction (rescale SE by √φ,
  divide the test statistic by φ) and reports how the significant fractions change
  (φ in the Results).
- `disp_compoisson.m` — COM-Poisson sensitivity check (Conway-Maxwell-Poisson, one extra
  dispersion parameter ν handling both over- and under-dispersion). Refits the encoding
  models on equal-complexity inputs (4 PCs) by MLE and checks whether the within-neuron
  winning input is unchanged relative to Poisson (revision only).

## IRF analysis (`IRF_analysis/`)
- `my_signals_toolbox.py` — IRF estimation (ridge least squares), transfer functions,
  fractional order α, segment analyses and plotting.
- `generate_synthetic_dataset.py` — white-noise input and an output mixing its integral,
  pass-through and derivative, with a fixed delay; `--analyze` runs the IRF analysis on it
  (Figure 6a).
- `direction_reanalysis/` — the IRF results of the paper: α by task, example IRFs, IRF
  quality and the positive vs negative velocity comparison (Figures 6b–f and 7, Extended
  Data Figures 5–7, Extended Data Table 3). See its
  [README](IRF_analysis/direction_reanalysis/README.md).

---

> **Note on paths.** All data and output folders are set in `paths.txt`; the MATLAB scripts
> no longer contain machine-specific paths. The raw data are not included in this repository.
