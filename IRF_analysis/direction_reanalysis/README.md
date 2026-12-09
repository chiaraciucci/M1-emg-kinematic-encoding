# IRF analysis for "M1 encoding during free grasp" (Revision 2)

This folder reproduces the impulse-response-function (IRF) results of the revised
paper: the fractional order α (Figure 7 and the numbers in the Results section
"GLM performance is consistent with differences in limb dynamics"), the example
IRFs and their α (Figure 6 b–f), IRF quality and repeatability (Extended Data
Figure 5), and the comparison of positive and negative velocity (Extended Data
Figures 6–7 and Extended Data Table 3).

It builds on Anton's IRF code in the parent folder (`FreeGraspIRFs-main`),
importing `my_signals_toolbox.py` and calling its functions wherever possible.
None of his files are modified, so this folder must stay inside `FreeGraspIRFs-main`.

## Requirements

* Python 3.10 or later with numpy, scipy, pandas and matplotlib (`requirements.txt`;
  tested with numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, matplotlib 3.10.9).
* The 11 data files `<session>_Combined.csv` (time, EMG and kinematics at 30 Hz):
  Arthur_CO_053, _058, _068, _076; Greyson_20191216, _20191218; Tot_20240117, _18, _19;
  Pop_20210712, Pop_20211105. The scripts look for them in, in order: the folder given
  by `--data-dir` or the `DR_DATA_DIR` environment variable, a `data/` folder here, and
  the lab's OneDrive `IRF analysis/Data files` folder.

## Reproducing everything

```
python run_all.py --paper-only            # the paper's results and figures (~7 min)
python run_all.py                         # plus the diagnostics of the re-analysis report (~30 min more)
python run_all.py --data-dir /path/to/data
```

The individual steps, in order:

| Step | Produces | Used for |
|---|---|---|
| `run_direction_analysis.py` | `results/direction_final_150lags.csv` | α for every IRF and for the x′ > 0, x′ < 0 and shifted-control subsets (Figs 6–7, ED Figs 6–7, ED Table 3) |
| `run_direction_analysis.py --half-lags 300 500` | `results/direction_final_300lags.csv`, `_500lags.csv` | Kernel-length check stated in the Methods |
| `run_cv_vaf.py` | `results/cv_vaf.csv` | Cross-validated VAF (Results; Fig 7 inclusion; ED Fig 5A) |
| `run_irf_segments.py` | `results/irf_segments.csv`, `results/irf_segments_mean_irfs.csv`, `results/irf_segments_segment_irfs.csv`, `figures/irf_segments/*.pdf` | Repeatability D_E (ED Fig 5B), mean IRFs (Fig 6 b–f), segment IRFs (ED Fig 5 C–G) |
| `run_checks.py segalpha` | `results/checks_segalpha.csv` | Per-120-s-segment α (Fig 7 whiskers) |
| `run_checks.py tau` | `results/checks_tau.csv` | Lag τ of the impulse-like IRFs (Results) |
| `paper_numbers.py` | `results/paper_numbers.txt`, `results/extended_data_table3.csv` | Every IRF number quoted in the paper and ED Table 3 |
| `make_figures.py` | `figures/*.png`, `figures/*.pdf` (editable text) | All figures |

Diagnostics of the re-analysis report (not needed for the paper): `run_checks.py
artifacts | alpha | spectra | bands | identity`, then `summarize.py`
(`results/summary.txt`).

## Figures

| File in `figures/` | Paper |
|---|---|
| `alpha_by_task_fixed_band` | Figure 7 |
| `irf_examples_fig6` | Figure 6 b–f (panel a, the synthetic examples, comes from Anton's code) |
| `ed_fig5_irf_quality` | Extended Data Figure 5 (A–G) |
| `irf_segments/<session> <IRF>_..._IRF_segs.pdf` | Anton's per-IRF segment plots for every IRF |
| `arm_grasp_split_IRFs` | Extended Data Figure 6 |
| `wrist_split_IRFs` | Extended Data Figure 7 |
| others | Diagnostic figures from the re-analysis report |

## Analysis settings

* IRFs: two-sided ridge least squares on z-scored signals, ±150 lags (±5 s), ridge
  10⁻³ × mean diagonal of UᵀU, Hann taper, 10-Hz kernel low-pass; full kernel used for
  prediction. Inputs are differences of antagonist EMGs (muscle pairs in `dr_common.py`).
* α: coherence-weighted slope of log|H| vs log f, H1 transfer function from the full
  recording (Welch, 6-s Hann windows, 50% overlap), 0.2–1.5 Hz, coherence ≥ 0.1, no clipping.
  Wrist: 0.05–0.5 Hz with 20-s windows. Per-segment α (Fig 7 whiskers) uses 120-s
  segments and coherence ≥ 0.2.
* Cross-validated VAF: leave-one-120-s-segment-out, median over segments (Anton's procedure).
* Direction analysis: masks from the sign of the 2-Hz low-passed position derivative;
  conditional IRFs fit to the masked output samples over the full recording, no
  re-centring; α from the substitute output y + h_c∗u − h_all∗u; shifted-mask control
  (masks rolled by half the recording); Wilcoxon signed-rank tests with Bonferroni
  correction over 12 comparisons, bootstrap 95% CIs (10,000 resamples).
* Data: Greyson 20191218 is limited to 100–800 s (FCR signal changed at 100 s);
  Greyson 20191216 is used in full (as in Lee's `movement_dynamics v6.py`; Anton's
  `movement_dynamics_ars.py` trims both).

## Files

| File | Purpose | Relation to Anton's code |
|---|---|---|
| `dr_common.py` | Settings, data loading, kernel estimator, masks, substitute output, fixed-band α | Same muscle pairs and signs; Greyson trimming differs (above). `estimate_kernel` equals his `TD_impulse_response` with the run settings (validated to machine precision) plus a re-centring option and a direct kernel half-width. Masks, prediction and substitute output call his functions. `fixed_band_alpha` replaces his adaptive power-law α. |
| `run_direction_analysis.py` | α for all samples, both directions and the shifted controls | Differs from his split in `plot_IRF_segments`: full-length masked kernels, no re-centring, ±150 lags, fixed-band α from full-recording spectra, coherence ≥ 0.1. |
| `run_cv_vaf.py` | Cross-validated VAF for ±150, ±300, ±500 lags | His procedure (`TD_impulse_response`, `_segment_cv_vaf`); reproduces his `CV_VAF_median` at ±500 lags. |
| `run_irf_segments.py` | Segment IRFs, D_E, mean IRFs, per-IRF PDFs | Calls his `plot_IRF_segments` and `_irf_energy_errors` with the paper's settings. |
| `run_checks.py` | Per-segment α, τ, and the report's diagnostics | `tau` uses his `fit_fractional_tf` with α fixed; the `artifacts` 120-s branch reproduces his original split analysis. |
| `paper_numbers.py` | Numbers quoted in the paper; ED Table 3 | New. |
| `summarize.py` | Numbers in the re-analysis report | New. |
| `make_figures.py` | All figures (Arial, no top/right axes; editable PDF) | New. |
| `run_all.py` | Runs every step in order | New. |

`IRF_direction_reanalysis_summary.pdf` is the re-analysis report that explains why
these settings were chosen.

## Note

`paper_numbers.py` prints cross-validated VAF to three decimals. The reach velocity
median is 0.2350 (0.23 to two decimals).
