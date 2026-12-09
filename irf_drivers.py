"""Shared code of the Python figure drivers (Figures 6-7, Extended Data Figures 5-7,
Extended Data Table 3).

Each driver runs the steps of IRF_analysis/direction_reanalysis that its figure needs,
in the order of run_all.py, and skips a step when its results already exist (pass
--recompute to run it again). Results are written to
IRF_analysis/direction_reanalysis/results and figures (PNG and PDF) to
IRF_analysis/direction_reanalysis/figures. The folder with the <session>_Combined.csv
files is the IRF_data entry of paths.txt.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IRF_DIR = ROOT / "IRF_analysis"
DR_DIR = IRF_DIR / "direction_reanalysis"
RESULTS = DR_DIR / "results"

# Analysis steps of run_all.py used by the figures, and the result files each one writes.
STEPS = {
    "direction": (["run_direction_analysis.py"], ["direction_final_150lags.csv"]),
    "cv_vaf": (["run_cv_vaf.py"], ["cv_vaf.csv"]),
    "segments": (["run_irf_segments.py"],
                 ["irf_segments.csv", "irf_segments_mean_irfs.csv", "irf_segments_segment_irfs.csv"]),
    "segalpha": (["run_checks.py", "segalpha"], ["checks_segalpha.csv"]),
    "tau": (["run_checks.py", "tau"], ["checks_tau.csv"]),
    "numbers": (["paper_numbers.py"], ["paper_numbers.txt", "extended_data_table3.csv"]),
}


def read_paths():
    """Entries of paths.txt ("name = folder"; relative folders are relative to the repository)."""
    cfg = {}
    for line in (ROOT / "paths.txt").read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        key, sep, val = s.partition("=")
        if not sep:
            raise ValueError(f"paths.txt: cannot read the line {s!r}")
        val = val.strip()
        if val and not Path(val).is_absolute():
            val = str(ROOT / val)
        cfg[key.strip()] = val
    return cfg


PATHS = read_paths()
if PATHS.get("IRF_data"):
    os.environ["DR_DATA_DIR"] = PATHS["IRF_data"]   # read by dr_common.py, also in the subprocesses


def output_dir():
    """The output folder of paths.txt (created if missing)."""
    out = Path(PATHS.get("output") or ROOT / "output")
    out.mkdir(parents=True, exist_ok=True)
    return out


def run(*names):
    """Run the named analysis steps in order, skipping those whose results exist."""
    recompute = "--recompute" in sys.argv
    for name in names:
        cmd, outputs = STEPS[name]
        if not recompute and all((RESULTS / f).is_file() for f in outputs):
            print(f">> {' '.join(cmd)}: results exist, skipped (use --recompute to rerun)")
            continue
        print(">>", " ".join(cmd), flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-B", str(DR_DIR / cmd[0])] + cmd[1:], check=True, cwd=DR_DIR)
        print(f"   done in {time.time() - t0:.0f} s", flush=True)


def figures():
    """The make_figures module of IRF_analysis/direction_reanalysis."""
    sys.path.insert(0, str(DR_DIR))
    import make_figures
    return make_figures
