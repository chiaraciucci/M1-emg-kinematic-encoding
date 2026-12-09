"""Extended Data Table 3 -- positive vs negative velocity and shifted controls, and the
IRF numbers quoted in the Results (cross-validated VAF, repeatability, alpha of the
Figure 6 examples and of Figure 7, lag tau).

Writes IRF_analysis/direction_reanalysis/results/extended_data_table3.csv and
results/paper_numbers.txt (also printed).

    python ed_table3_direction_tests.py [--recompute]
"""
import irf_drivers as d

d.run("direction", "cv_vaf", "segments", "tau", "numbers")
print((d.RESULTS / "paper_numbers.txt").read_text())
