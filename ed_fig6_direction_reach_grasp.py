"""Extended Data Figure 6 -- alpha for positive and negative velocity, reach and grasp.

alpha of the IRFs fit to the samples with x' > 0 and x' < 0, and of the shifted-mask
controls, for position and velocity outputs. Writes
IRF_analysis/direction_reanalysis/figures/arm_grasp_split_IRFs.png/.pdf.
The statistics are in Extended Data Table 3 (ed_table3_direction_tests.py).

    python ed_fig6_direction_reach_grasp.py [--recompute]
"""
import irf_drivers as d

d.run("direction")
d.figures().figure7()
