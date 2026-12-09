"""Extended Data Figure 7 -- alpha for positive and negative velocity, wrist (0.05-0.5 Hz).

Writes IRF_analysis/direction_reanalysis/figures/wrist_split_IRFs.png/.pdf.

    python ed_fig7_direction_wrist.py [--recompute]
"""
import irf_drivers as d

d.run("direction")
d.figures().figure8()
