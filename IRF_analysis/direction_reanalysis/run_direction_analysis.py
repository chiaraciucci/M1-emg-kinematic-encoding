"""
run_direction_analysis.py -- final direction analysis (report sections 5 and 6).

For each IRF: kernels for all samples, x'>0, x'<0 and the two shifted-mask
controls are fit on the full-length recording (no re-centring); alpha of each
is the fixed-band slope of the full-recording Welch transfer function of the
substitute output (all samples: of the recorded output). Arm and hand use
0.2-1.5 Hz with 6-s windows; the wrist uses 0.05-0.5 Hz with 20-s windows.

Results: results/direction_final_<half_lags>lags.csv (one row per IRF).
Per-session files go to results/direction_final_<half_lags>lags/ so the
sessions can be run in several batches; the combined file is rebuilt each time.

Example:
    python run_direction_analysis.py                     # +-150 lags, all 11 sessions
    python run_direction_analysis.py --half-lags 150 300 500   # kernel-length check
"""
import time

import numpy as np
import pandas as pd

import dr_common as dr


def analyse_session(session, half_lags, coh_min, data_dir=None):
    band, nperseg = dr.band_for(session)
    rows = []
    for irf, u, y, position in dr.load_analyses(session, data_dir):
        h_all = dr.estimate_kernel(u, y, half_lags)
        y_hat = dr.predict(h_all, u, y)
        row = dict(session=session, irf=irf, segment=dr.segment_of(irf), kind=dr.kind_of(irf),
                   half_lags=half_lags, band=f"{band[0]}-{band[1]} Hz", coh_min=coh_min,
                   n_samples=len(u), vaf_in_sample=1 - np.var(y - y_hat) / np.var(y))
        # all samples: alpha of the recorded output
        row["alpha_all"], row["nfreq_all"] = dr.fixed_band_alpha(u, y, band, nperseg, coh_min)
        # conditions: alpha of the substitute output built from the conditional kernel
        for cond, mask in dr.condition_masks(position).items():
            h_c = dr.estimate_kernel(u, y, half_lags, rows=mask, recenter=False)
            y_c = dr.substitute_output(y, u, h_all, h_c)
            row[f"alpha_{cond}"], row[f"nfreq_{cond}"] = dr.fixed_band_alpha(
                u, y_c, band, nperseg, coh_min)
        rows.append(row)
    return rows


def main():
    def extra(ap):
        ap.add_argument("--half-lags", type=int, nargs="*", default=[dr.HALF_LAGS],
                        help="kernel half-width(s) in lags (default 150 = +-5 s)")
        ap.add_argument("--coh-min", type=float, default=dr.COH_MIN,
                        help="coherence threshold for the alpha fit (default 0.1)")
    args = dr.parse_common_args(__doc__.splitlines()[1], extra)
    for half in args.half_lags:
        part_dir = dr.RESULTS_DIR / f"direction_final_{half}lags"
        part_dir.mkdir(parents=True, exist_ok=True)
        for session in args.sessions:
            t0 = time.time()
            rows = analyse_session(session, half, args.coh_min, args.data_dir)
            pd.DataFrame(rows).to_csv(part_dir / f"{session}.csv", index=False)
            print(f"+-{half} lags  {session}: {time.time() - t0:.0f} s", flush=True)
        parts = sorted(part_dir.glob("*.csv"))
        combined = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        combined.to_csv(dr.RESULTS_DIR / f"direction_final_{half}lags.csv", index=False)


if __name__ == "__main__":
    main()
