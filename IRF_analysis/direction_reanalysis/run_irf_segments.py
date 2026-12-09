"""
run_irf_segments.py -- segment IRFs, repeatability and CV VAF with the paper's settings.

Runs Anton's ``plot_IRF_segments`` (my_signals_toolbox.py) on every IRF with the
settings used in the revised paper: +-150-lag kernels (n_lags 30 kept for display
+ n_buffer 120), 120-s segments, normalised inputs, relative ridge, 10-Hz kernel
low-pass, full-kernel prediction, cross-validated VAF, and Lee's v6 data handling
(only Greyson 20191218 trimmed). Alpha is not fitted here (the paper uses the
fixed-band alpha of run_direction_analysis.py).

Outputs
  figures/irf_segments/*.pdf          Anton's per-IRF panels (segment IRFs, mean IRF, D_E)
  results/irf_segments.csv            per IRF: CV VAF, pooled energy error D_E (real) and
                                      the pooled D_E of its time-shuffled null
  results/irf_segments_mean_irfs.csv  mean IRF (+-1 s) per IRF, used for Figure 6 b-f
  results/irf_segments_segment_irfs.csv  the +-1 s IRF of every 120-s segment (Extended Data Fig. 5 C-G)
Per-session parts go to results/irf_segments/ so the run can be split into batches.
"""
import tempfile
import time

from pathlib import Path

import numpy as np
import pandas as pd

import dr_common as dr


def copy_with_retry(src, dst, tries=5):
    for k in range(tries):
        try:
            dst.write_bytes(src.read_bytes())
            return
        except OSError:
            time.sleep(2)
    print(f"could not write {dst}")


def main():
    args = dr.parse_common_args(__doc__.splitlines()[1])
    part_dir = dr.RESULTS_DIR / "irf_segments"
    part_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = dr.FIG_DIR / "irf_segments"
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Anton's code writes each PDF directly; writing to a temporary folder first and then
    # copying avoids failures when a target file is open or being synced (e.g. OneDrive).
    tmp_dir = Path(tempfile.mkdtemp())
    for session in args.sessions:
        t0 = time.time()
        rows, irf_rows, seg_rows = [], [], []
        for irf, u, y, _ in dr.load_analyses(session, args.data_dir):
            in_name, out_name = (s.strip() for s in irf.replace("_to_", " to ").split(" to "))
            _, mean_irf, _, _, fits = dr.st.plot_IRF_segments(
                dr.FS, u, y, in_name, out_name, f"{session} {irf}",
                n_lags=dr.N_KEEP, n_buffer=dr.HALF_LAGS - dr.N_KEEP, seg_sec=120, overlap=0.0,
                save_pdf=True, save_png=False, save_dir=str(tmp_dir), fit_model=False,
                vaf_mode="full", cv_vaf=True, irf_lpf=dr.IRF_LPF, normalize=True,
                ridge_relative=True, split_deriv=False)
            # Repeatability (Extended Data Fig. 5B): pooled normalised energy error D_E of the
            # segment IRFs about their mean, and its time-shuffled-output null, computed with
            # Anton's _irf_energy_errors (plot_IRF_segments only does this when fit_model=True).
            starts = range(0, len(u) - dr.SEG_LEN + 1, dr.SEG_LEN)
            seg_pairs = [(u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN]) for s in starts]
            _, _, de_real, de_shuf = dr.st._irf_energy_errors(
                seg_pairs, fits["irfs"], fits["mean_irf"], dr.N_KEEP, dr.FS, False, 0.0, "full",
                True, True, dr.IRF_LPF, n_buffer=dr.HALF_LAGS - dr.N_KEEP)
            rows.append(dict(session=session, irf=irf, segment=dr.segment_of(irf), kind=dr.kind_of(irf),
                             cv_vaf=float(np.median(fits["cv_vaf"])), de_pooled=float(de_real),
                             de_pooled_shuffled=float(de_shuf)))
            lags = np.arange(-dr.N_KEEP, dr.N_KEEP + 1) / dr.FS
            irf_rows += [dict(session=session, irf=irf, lag_s=l, h=h) for l, h in zip(lags, mean_irf)]
            for k, h_seg in enumerate(fits["irfs"]):
                seg_rows += [dict(session=session, irf=irf, segment_index=k, lag_s=l, h=h)
                             for l, h in zip(lags, h_seg)]
        for pdf in tmp_dir.glob("*.pdf"):
            copy_with_retry(pdf, fig_dir / pdf.name)
            pdf.unlink()
        pd.DataFrame(rows).to_csv(part_dir / f"{session}.csv", index=False)
        pd.DataFrame(irf_rows).to_csv(part_dir / f"{session}_mean_irfs.csv", index=False)
        pd.DataFrame(seg_rows).to_csv(part_dir / f"{session}_segment_irfs.csv", index=False)
        print(f"irf_segments  {session}: {time.time() - t0:.0f} s", flush=True)
    files = sorted(part_dir.glob("*.csv"))
    kind_of_file = lambda p: ("mean" if p.stem.endswith("_mean_irfs") else
                              "segment" if p.stem.endswith("_segment_irfs") else "summary")
    for name, want in (("irf_segments", "summary"), ("irf_segments_mean_irfs", "mean"),
                       ("irf_segments_segment_irfs", "segment")):
        parts = [p for p in files if kind_of_file(p) == want]
        pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv(
            dr.RESULTS_DIR / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
