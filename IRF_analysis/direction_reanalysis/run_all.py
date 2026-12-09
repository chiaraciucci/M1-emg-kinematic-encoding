"""
run_all.py -- reproduce every IRF result, number and figure in order.

    python run_all.py [--data-dir PATH] [--paper-only]

--paper-only runs just the steps behind the paper (about 10 minutes); without it the
diagnostic checks from the re-analysis report are run as well (about 30 minutes more,
mostly run_checks.py artifacts).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

PAPER = [
    ["run_direction_analysis.py"],                                   # alpha, direction split (+-150 lags)
    ["run_direction_analysis.py", "--half-lags", "300", "500"],     # kernel-length check (Methods)
    ["run_cv_vaf.py"],                                               # cross-validated VAF
    ["run_irf_segments.py"],                                         # segment IRFs, D_E, mean IRFs (Fig. 6)
    ["run_checks.py", "segalpha"],                                   # Figure 7 whiskers
    ["run_checks.py", "tau"],                                        # lag tau (Results)
    ["paper_numbers.py"],                                            # numbers quoted in the paper
]
REPORT = [
    ["run_checks.py", "artifacts"],
    ["run_checks.py", "alpha"],
    ["run_checks.py", "spectra"],
    ["run_checks.py", "bands"],
    ["run_checks.py", "identity"],
    ["summarize.py"],
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--paper-only", action="store_true")
    args = ap.parse_args()
    steps = PAPER + ([] if args.paper_only else REPORT) + [["make_figures.py"]]
    if args.paper_only:
        steps[-1] = ["make_figures.py", "--paper-only"]
    for step in steps:
        cmd = [sys.executable, "-B", str(HERE / step[0])] + step[1:]
        if args.data_dir and step[0].startswith(("run_",)):
            cmd += ["--data-dir", args.data_dir]
        print(">>", " ".join(step), flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True, cwd=HERE)
        print(f"   done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
