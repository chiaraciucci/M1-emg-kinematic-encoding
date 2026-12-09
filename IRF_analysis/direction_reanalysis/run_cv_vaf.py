"""
run_cv_vaf.py -- cross-validated VAF of the all-samples IRFs for several kernel lengths.

Uses Anton's own procedure: leave-one-segment-out over 120-s segments, each
held-out segment predicted by the mean kernel of the other segments
(``_segment_cv_vaf``), median over segments. Kernels come from Anton's
``TD_impulse_response`` with his run settings, so the +-500-lag values reproduce
the CV_VAF_median column of his "IRF split summary.txt" (except Greyson
20191216, which he trims and we do not).

Results: results/cv_vaf.csv (one row per IRF and kernel length).
"""
import numpy as np

import dr_common as dr

TOOLBOX_SETTINGS = dict(detrend=False, smooth_lambda=0.0, vaf_mode="full", normalize=True,
                        ridge_relative=True, samp_rate=dr.FS, irf_lpf=dr.IRF_LPF,
                        return_full=True)


def main():
    def extra(ap):
        ap.add_argument("--half-lags", type=int, nargs="*", default=[150, 300, 500])
    args = dr.parse_common_args(__doc__.splitlines()[1], extra)
    rows = []
    for session in args.sessions:
        for irf, u, y, _ in dr.load_analyses(session, args.data_dir):
            starts = np.arange(0, len(u) - dr.SEG_LEN + 1, dr.SEG_LEN)
            for half in args.half_lags:
                kernels = [dr.st.TD_impulse_response(
                    u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN], dr.N_KEEP,
                    n_buffer=half - dr.N_KEEP, **TOOLBOX_SETTINGS)[0] for s in starts]
                vafs, _ = dr.st._segment_cv_vaf(u, y, starts, dr.SEG_LEN, kernels, False)
                rows.append(dict(session=session, irf=irf, segment=dr.segment_of(irf),
                                 kind=dr.kind_of(irf), half_lags=half,
                                 cv_vaf=float(np.median(vafs)), n_segments=len(starts)))
        print(session, flush=True)
    dr.save_csv(rows, "cv_vaf")


if __name__ == "__main__":
    main()
