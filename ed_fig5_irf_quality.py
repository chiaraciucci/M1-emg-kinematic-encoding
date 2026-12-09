"""Extended Data Figure 5 -- IRF quality and repeatability.

A: cross-validated VAF of every IRF; B: dispersion index (energy error) of the 120-s
segment IRFs, data vs shuffled null; C-G: segment IRFs of the Figure 6 examples. Writes
IRF_analysis/direction_reanalysis/figures/ed_fig5_irf_quality.png/.pdf; the segment
IRFs of every IRF are in figures/irf_segments/.

    python ed_fig5_irf_quality.py [--recompute]
"""
import irf_drivers as d

d.run("segments")
d.figures().figure_ed5()
