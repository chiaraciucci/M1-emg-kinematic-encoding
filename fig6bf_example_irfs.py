"""Figure 6 b-f -- example IRFs between antagonist EMG and one kinematic degree of freedom.

b: PO and c: TO index finger (grasp), d: AR hand position x and y, e: AR hand velocity
(reach), f: GR wrist. Mean of the 120-s segment IRFs (+-150-lag kernels) with the alpha
of each IRF. Writes IRF_analysis/direction_reanalysis/figures/irf_examples_fig6.png/.pdf.

    python fig6bf_example_irfs.py [--recompute]
"""
import irf_drivers as d

d.run("direction", "segments")
d.figures().figure_irf_examples()
