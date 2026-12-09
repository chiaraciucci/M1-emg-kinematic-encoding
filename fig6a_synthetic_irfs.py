"""Figure 6a -- IRFs of synthetic signals: delayed copy, integrator and differentiator.

White-noise input (600 s at 30 Hz, like the recordings); the output is the input
(--passthrough), its leaky integral (--integral) or its derivative (--differential),
delayed by 4 samples, plus output noise. Each dataset is generated and analysed with
IRF_analysis/generate_synthetic_dataset.py --analyze (+-30-lag IRF, alpha).

The generator differs from the description in the Results: it does not low-pass the
output at 4 Hz, the integrator is leaky (time constant 2 s), and the noise is uniform
with 1/3 of the output variance (--noise 1). Change ARGS below to explore other settings.

Writes to the output folder of paths.txt, for each mix: fig6a_<mix>.csv (the signals)
and fig6a_<mix>_<n>.pdf (the analysis figures). --show displays the figures instead.

    python fig6a_synthetic_irfs.py [--show]
"""
import sys
import warnings

import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")                    # save the figures instead of showing them
    warnings.filterwarnings("ignore", message=".*non-interactive.*")
import matplotlib.pyplot as plt              # noqa: E402

import irf_drivers as d                      # noqa: E402

sys.path.insert(0, str(d.IRF_DIR))
import generate_synthetic_dataset as gsd     # noqa: E402

ARGS = ["--delay", str(4 / 30), "--seed", "0", "--analyze"]   # 4-sample delay at 30 Hz

out = d.output_dir()
for mix in ("passthrough", "integral", "differential"):
    gsd.main(["-o", str(out / f"fig6a_{mix}.csv"), f"--{mix}", "1"] + ARGS)
    if "--show" not in sys.argv:
        for i, num in enumerate(plt.get_fignums(), start=1):
            plt.figure(num).savefig(out / f"fig6a_{mix}_{i}.pdf")
        plt.close("all")
