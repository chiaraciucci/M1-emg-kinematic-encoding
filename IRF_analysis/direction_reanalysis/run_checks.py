"""
run_checks.py -- the diagnostic analyses behind report sections 2-4.

These reproduce the intermediate steps that led to the final analysis. They use
Anton's settings where the report compares against his method (+-500 lags,
120-s segments, coherence threshold 0.2 for the 120-s spectra).

Subcommands (each writes results/checks_<name>.csv; per-session parts go to
results/checks_<name>/ so long runs can be split into batches):

  artifacts   Section 2 table. Adaptive (Anton's) alpha for: all samples; the
              120-s split exactly as Anton ran it (re-centred, per-segment
              kernels); full-signal kernels with and without re-centring.
              Each condition also has its shifted-mask control.
  alpha       Section 3 / Figure 1. Per 120-s segment of the recorded output:
              adaptive alpha, its window and whether it hit the +-1.5 clip, and
              the fixed-band alpha. Plus fixed-band alpha (median over 120-s
              segments) of the direction substitute outputs from full-signal
              +-500-lag kernels without re-centring.
  spectra     Section 4 / Figure 2. Coherence and |H| per 120-s segment for the
              arm and hand position IRFs.
  bands       Section 4 band sensitivity (120-s spectra, +-500 lags).
  segalpha    Spread for the Figure 7 replacement: fixed-band alpha of the recorded output
              in each 120-s segment (band and window as in the final analysis, coherence
              threshold 0.2 because each segment has few Welch averages).
  tau         Lag tau of the impulse-like IRFs (-0.5 <= alpha <= 0.3, CV VAF > 0.05; Results):
              the fractional model fitted with alpha fixed at the final fixed-band value.
              Needs results/direction_final_150lags.csv and results/cv_vaf.csv.
  identity    Section 2 note. Is the velocity prediction the derivative of the
              position prediction, for all samples, a direction mask and a
              random half of the samples?

Example:  python run_checks.py artifacts --sessions Arthur_CO_053 Arthur_CO_058
"""
import sys
import time

import numpy as np
import pandas as pd

import dr_common as dr

ANTON_HALF_LAGS = 500           # n_lags 30 + n_buffer 470 in Anton's runs
CHUNK_COH_MIN = 0.2             # threshold used with the 20-average 120-s spectra
BANDS = [(0.2, 1.5), (0.3, 1.0), (0.2, 1.2), (0.4, 1.5), (0.2, 2.0)]


def chunks(n):
    return range(0, n - dr.SEG_LEN + 1, dr.SEG_LEN)


def fixed_chunk(band=dr.BAND_ARM_HAND):
    """Fixed-band alpha on a 120-s segment (Anton's default nperseg = N/20 = 180)."""
    return lambda u, y: dr.fixed_band_alpha(u, y, band, dr.NPERSEG_ARM_HAND, CHUNK_COH_MIN)[0]


# --------------------------------------------------------------------------
def check_artifacts(session, irf, u, y, position):
    half = ANTON_HALF_LAGS
    row = {"alpha_all": dr.chunk_median(dr.adaptive_alpha, u, y)}
    # (a) Anton's 120-s split: per-segment kernels and masks, re-centred subsets
    pos_m, neg_m = dr.direction_masks(position)
    vals = {k: [] for k in ("pos", "neg", "pos_sh", "neg_sh")}
    for s in chunks(len(u)):
        uk, yk = u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN]
        h_all = dr.estimate_kernel(uk, yk, half)
        for key, mask in (("pos", pos_m), ("neg", neg_m)):
            m = mask[s:s + dr.SEG_LEN]
            if m.sum() <= 2 * half + 1:           # Anton skips under-determined segments
                vals[key].append(np.nan); vals[key + "_sh"].append(np.nan)
                continue
            for k, mm in ((key, m), (key + "_sh", np.roll(m, dr.SEG_LEN // 2))):
                h_c = dr.estimate_kernel(uk, yk, half, rows=mm, recenter=True)
                vals[k].append(dr.adaptive_alpha(uk, dr.substitute_output(yk, uk, h_all, h_c)))
    for k, v in vals.items():
        row[f"seg120_{k}"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    # (b) full-signal kernels, with and without re-centring
    h_all = dr.estimate_kernel(u, y, half)
    for k, mask in dr.condition_masks(position).items():
        for recenter, tag in ((True, "full_recentred"), (False, "full")):
            h_c = dr.estimate_kernel(u, y, half, rows=mask, recenter=recenter)
            row[f"{tag}_{k}"] = dr.chunk_median(
                dr.adaptive_alpha, u, dr.substitute_output(y, u, h_all, h_c))
    return [row]


def check_alpha(session, irf, u, y, position):
    rows = []
    for i, s in enumerate(chunks(len(u))):
        uk, yk = u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN]
        fit = dr.st.fit_fractional_tf(uk, yk, dr.FS, n_hops=20, seed=0)
        rows.append(dict(level="segment", segment_index=i, adaptive_alpha=fit["alpha"],
                         window_lo=fit.get("alpha_f_lo"), window_hi=fit.get("alpha_f_hi"),
                         clipped=bool(np.isfinite(fit["alpha"]) and abs(fit["alpha"]) >= 1.499),
                         fixed_alpha=fixed_chunk()(uk, yk)))
    h_all = dr.estimate_kernel(u, y, ANTON_HALF_LAGS)
    cond = dict(level="conditions")
    for k, mask in dr.condition_masks(position).items():
        h_c = dr.estimate_kernel(u, y, ANTON_HALF_LAGS, rows=mask, recenter=False)
        cond[f"fixed_{k}"] = dr.chunk_median(fixed_chunk(), u, dr.substitute_output(y, u, h_all, h_c))
    rows.append(cond)
    return rows


def check_spectra(session, irf, u, y, position):
    if dr.kind_of(irf) == "vel" or dr.segment_of(irf) == "Wrist":
        return []                                 # coherence is identical for velocity
    rows = []
    for i, s in enumerate(chunks(len(u))):
        f, _, H, coh, _ = dr.st.empirical_transfer_function(
            u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN], dr.FS, nperseg=dr.NPERSEG_ARM_HAND)
        rows += [dict(segment_index=i, f=fi, coherence=ci, magnitude=abs(hi))
                 for fi, ci, hi in zip(f, coh, H)]
    return rows


def check_bands(session, irf, u, y, position):
    h_all = dr.estimate_kernel(u, y, ANTON_HALF_LAGS)
    outputs = {"all": y}
    for k, mask in dr.condition_masks(position).items():
        h_c = dr.estimate_kernel(u, y, ANTON_HALF_LAGS, rows=mask, recenter=False)
        outputs[k] = dr.substitute_output(y, u, h_all, h_c)
    rows = []
    for band in BANDS:
        row = {"band": f"{band[0]}-{band[1]} Hz"}
        for k, yy in outputs.items():
            row[f"alpha_{k}"] = dr.chunk_median(fixed_chunk(band), u, yy)
        rows.append(row)
    return rows


def check_segalpha(session, irf, u, y, position):
    band, nperseg = dr.band_for(session)
    return [dict(segment_index=i, alpha=dr.fixed_band_alpha(
                u[s:s + dr.SEG_LEN], y[s:s + dr.SEG_LEN], band, nperseg, CHUNK_COH_MIN)[0])
            for i, s in enumerate(chunks(len(u)))]


def check_tau(data_dir=None, cv_min=0.05):
    d = pd.read_csv(dr.RESULTS_DIR / f"direction_final_{dr.HALF_LAGS}lags.csv")
    cv = pd.read_csv(dr.RESULTS_DIR / "cv_vaf.csv")
    cv = cv[cv.half_lags == dr.HALF_LAGS][["session", "irf", "cv_vaf"]]
    d = d.merge(cv, on=["session", "irf"])
    d = d[(d.cv_vaf > cv_min) & (d.alpha_all >= -0.5) & (d.alpha_all <= 0.3)]
    rows = []
    for _, r in d.iterrows():
        an = {a[0]: a for a in dr.load_analyses(r.session, data_dir)}
        _, u, y, _ = an[r.irf]
        band, nperseg = dr.band_for(r.session)
        fit = dr.st.fit_fractional_tf(u, y, dr.FS, n_hops=20, seed=0, coh_min=dr.COH_MIN,
                                      nperseg=nperseg, alpha_fixed=r.alpha_all)
        rows.append(dict(session=r.session, irf=r.irf, segment=r.segment, kind=r.kind,
                         alpha=r.alpha_all, tau_s=fit["tau"]))
    return rows


def check_identity(data_dir=None):
    """Velocity vs derivative of position predictions (Arthur_CO_053, adl_mdl)."""
    an = dict((a[0], a) for a in dr.load_analyses("Arthur_CO_053", data_dir))
    _, u, y_pos, position = an["adl_mdl_to_pos_X"]
    y_vel = an["adl_mdl_to_vel_X"][2]
    pos_m, _ = dr.direction_masks(position)
    rng = np.random.default_rng(0)
    rows = []
    for label, mask in (("all samples", None), ("x'>0 mask", pos_m),
                        ("random half of samples", rng.random(len(u)) < 0.5)):
        p_pos = dr.predict(dr.estimate_kernel(u, y_pos, ANTON_HALF_LAGS, rows=mask), u, y_pos)
        p_vel = dr.predict(dr.estimate_kernel(u, y_vel, ANTON_HALF_LAGS, rows=mask), u, y_vel)
        d_pos = np.gradient(p_pos, 0.033)
        rows.append(dict(fit=label, corr=float(np.corrcoef(p_vel, d_pos)[0, 1]),
                         rms_ratio=float(np.std(d_pos) / np.std(p_vel))))
    return rows


CHECKS = {"artifacts": check_artifacts, "alpha": check_alpha,
          "spectra": check_spectra, "bands": check_bands, "segalpha": check_segalpha}


def main():
    name = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None
    if name not in list(CHECKS) + ["identity", "tau"]:
        sys.exit(__doc__)
    args = dr.parse_common_args(f"run_checks.py {name}")
    if name == "identity":
        dr.save_csv(check_identity(args.data_dir), "checks_identity")
        return
    if name == "tau":
        dr.save_csv(check_tau(args.data_dir), "checks_tau")
        return
    part_dir = dr.RESULTS_DIR / f"checks_{name}"
    part_dir.mkdir(parents=True, exist_ok=True)
    for session in args.sessions:
        t0 = time.time()
        rows = []
        for irf, u, y, position in dr.load_analyses(session, args.data_dir):
            for r in CHECKS[name](session, irf, u, y, position):
                rows.append(dict(session=session, irf=irf, segment=dr.segment_of(irf),
                                 kind=dr.kind_of(irf), **r))
        if rows:                                  # e.g. no spectra rows for the wrist
            pd.DataFrame(rows).to_csv(part_dir / f"{session}.csv", index=False)
        print(f"{name}  {session}: {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_csv(p) for p in sorted(part_dir.glob("*.csv"))]
    pd.concat(parts, ignore_index=True).to_csv(dr.RESULTS_DIR / f"checks_{name}.csv", index=False)


if __name__ == "__main__":
    main()
