"""Figure 7 -- fractional order alpha of the EMG-to-kinematics IRFs, by task.

One point per IRF with cross-validated VAF > 0.05, position and velocity outputs;
whiskers span the interquartile range of the per-120-s-segment alpha. Writes
IRF_analysis/direction_reanalysis/figures/alpha_by_task_fixed_band.png/.pdf.
The numbers quoted in the Results are written by ed_table3_direction_tests.py.

    python fig7_alpha_by_task.py [--recompute]
"""
import irf_drivers as d

d.run("direction", "cv_vaf", "segalpha")
d.figures().figure9()
