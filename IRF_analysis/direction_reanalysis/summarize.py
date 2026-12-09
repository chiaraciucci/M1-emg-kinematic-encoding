"""
summarize.py -- the numbers quoted in the report, computed from results/*.csv.

Run after run_direction_analysis.py (+-150, 300, 500 lags), run_cv_vaf.py and
the run_checks.py subcommands. Prints the tables and writes them to
results/summary.txt. Statistics are paired Wilcoxon signed-rank tests across
IRFs (n given; tests need n >= 6).
"""
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import dr_common as dr

R = dr.RESULTS_DIR


def iqr(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.percentile(x, 75) - np.percentile(x, 25) if x.size else np.nan


def paired(a, b):
    """'median diff (|typical|), p, n' for paired differences a - b."""
    d = (a - b).dropna()
    p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else np.nan
    return f"{d.median():+.2f} (|{d.abs().median():.2f}|), p={p:.3f}, n={len(d)}"


def section2():
    a = pd.read_csv(R / "checks_artifacts.csv")
    print("== Section 2: adaptive alpha, medians (x'>0 / x'<0) ==")
    cols = [("120-s split", "seg120_pos", "seg120_neg"), ("120-s shifted", "seg120_pos_sh", "seg120_neg_sh"),
            ("full split", "full_recentred_pos", "full_recentred_neg"),
            ("full shifted", "full_recentred_pos_sh", "full_recentred_neg_sh"),
            ("full split, no re-centring", "full_pos", "full_neg")]
    for (seg, kind), x in a.groupby(["segment", "kind"]):
        s = f"{seg:5s} {kind}: all {x.alpha_all.median():+.2f}"
        for lab, p, n in cols:
            s += f" | {lab} {x[p].median():+.2f}/{x[n].median():+.2f}"
        print(s)
    arm_v = a[(a.segment == "Arm") & (a.kind == "vel")]
    print("Arm velocity, split - shifted, re-centred:   x'>0", paired(arm_v.full_recentred_pos, arm_v.full_recentred_pos_sh),
          "| x'<0", paired(arm_v.full_recentred_neg, arm_v.full_recentred_neg_sh))
    print("Arm velocity, split - shifted, no re-centring: x'>0", paired(arm_v.full_pos, arm_v.full_pos_sh),
          "| x'<0", paired(arm_v.full_neg, arm_v.full_neg_sh))
    for (seg, kind), x in a.groupby(["segment", "kind"]):
        print(f"  {seg} {kind}: shifted - all, 120-s {np.nanmedian(x.seg120_pos_sh - x.alpha_all):+.2f}"
              f" | full {np.nanmedian(x.full_pos_sh - x.alpha_all):+.2f}")
    print(pd.read_csv(R / "checks_identity.csv").round(3).to_string(index=False))


def section3():
    a = pd.read_csv(R / "checks_alpha.csv")
    seg = a[a.level == "segment"]
    print("\n== Section 3: per-120-s-segment alpha of the recorded output ==")
    for (g, k), x in seg.groupby(["segment", "kind"]):
        per = x.groupby(["session", "irf"])
        print(f"{g:5s} {k}: within-session IQR adaptive {per.adaptive_alpha.agg(iqr).median():.2f}"
              f" fixed {per.fixed_alpha.agg(iqr).median():.2f} | clipped {x.clipped.mean():.0%}"
              f" | window {x.window_lo.median():.2f}-{x.window_hi.median():.2f} Hz")
    clipped = seg[(seg.segment == "Arm") & seg.clipped]
    print(f"Arm clipped segments: n={len(clipped)}, window {clipped.window_lo.median():.2f}-"
          f"{clipped.window_hi.median():.2f} Hz (with a window: {clipped.window_lo.notna().sum()})")
    cond = a[(a.level == "conditions") & (a.segment == "Arm")]
    art = pd.read_csv(R / "checks_artifacts.csv")
    art = art[art.segment == "Arm"]
    for k, x in cond.groupby("kind"):
        y = art[art.kind == k]
        print(f"Arm {k}: x'>0 - x'<0 adaptive {paired(y.full_pos, y.full_neg)} | fixed {paired(x.fixed_pos, x.fixed_neg)}")


def section4():
    s = pd.read_csv(R / "checks_spectra.csv")
    print("\n== Section 4: local slopes of position |H| (median over segments) ==")

    def slope(x, lo, hi):
        b = x[(x.f >= lo) & (x.f <= hi) & (x.coherence >= 0.2)]
        if len(b) < 3:
            return np.nan
        w = np.sqrt(b.coherence.to_numpy())
        X = np.column_stack([np.log10(b.f), np.ones(len(b))]) * w[:, None]
        return np.linalg.lstsq(X, np.log10(b.magnitude) * w, rcond=None)[0][0]
    rows = []
    for key, x in s.groupby(["segment", "session", "irf", "segment_index"]):
        rows.append(dict(segment=key[0], **{f"{lo}-{hi}": slope(x, lo, hi) for lo, hi in
                                             [(0.2, 0.8), (0.6, 1.5), (1.0, 2.0), (1.5, 3.0)]}))
    print(pd.DataFrame(rows).groupby("segment").median().round(2).to_string())
    b = pd.read_csv(R / "checks_bands.csv")
    print("Band sensitivity (120-s spectra, +-500 lags): median all-samples alpha; x'>0 - x'<0")
    for (g, k, band), x in b[b.segment != "Wrist"].groupby(["segment", "kind", "band"]):
        print(f"  {g:5s} {k} {band:12s} all {x.alpha_all.median():+.2f} | dir {paired(x.alpha_pos, x.alpha_neg)}")


def section5(half=dr.HALF_LAGS):
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    print(f"\n== Sections 5-6: final analysis, +-{half} lags ==")
    for (g, k), x in d.groupby(["segment", "kind"]):
        print(f"{g:5s} {k}: n={len(x)} valid all={x.alpha_all.notna().sum()} all {x.alpha_all.median():+.2f}"
              f" | x'>0-x'<0 {paired(x.alpha_pos, x.alpha_neg)} | x'>0-shift {paired(x.alpha_pos, x.alpha_pos_sh)}"
              f" | x'<0-shift {paired(x.alpha_neg, x.alpha_neg_sh)}")
    w = d[d.segment == "Wrist"]
    print("Wrist pooled pos+vel: x'>0-x'<0", paired(w.alpha_pos, w.alpha_neg),
          "| x'>0-shift", paired(w.alpha_pos, w.alpha_pos_sh), "| x'<0-shift", paired(w.alpha_neg, w.alpha_neg_sh))
    idx = d.set_index(["session", "irf"])
    diffs = [[idx.loc[(s, i)][c] - idx.loc[(s, dr.matching_position_irf(i))][c]
              for c in ("alpha_all", "alpha_pos", "alpha_neg")]
             for (s, i) in idx.index if dr.kind_of(i) == "vel"]
    segs = [dr.segment_of(i) for (s, i) in idx.index if dr.kind_of(i) == "vel"]
    diffs = pd.DataFrame(diffs, columns=["all", "pos", "neg"]).assign(segment=segs)
    print("velocity minus position alpha (median):", diffs.groupby("segment").median().round(2).to_dict("index"))


def kernel_length():
    print("\n== Kernel length ==")
    d = pd.concat([pd.read_csv(R / f"direction_final_{h}lags.csv") for h in (150, 300, 500)])
    for (g, k), x in d.groupby(["segment", "kind"]):
        s = f"{g:5s} {k}:"
        for h, y in x.groupby("half_lags"):
            s += f" | +-{h}: alpha {y.alpha_all.median():+.2f} dir {paired(y.alpha_pos, y.alpha_neg)}"
        print(s)
    p = d.pivot_table(index=["segment", "session", "irf"], columns="half_lags", values=["alpha_pos", "alpha_neg"])
    for h in (150, 300):
        ch = np.abs(np.r_[p[("alpha_pos", h)] - p[("alpha_pos", 500)], p[("alpha_neg", h)] - p[("alpha_neg", 500)]])
        print(f"median |split alpha change| +-{h} vs +-500: {np.nanmedian(ch):.3f}")
    c = pd.read_csv(R / "cv_vaf.csv")
    print("CV VAF (median):")
    print(c.pivot_table(index=["segment", "kind"], columns="half_lags", values="cv_vaf", aggfunc="median").round(3).to_string())
    print("IRFs with CV VAF > 0.05:")
    print(c.assign(ok=c.cv_vaf > 0.05).pivot_table(index=["segment", "kind"], columns="half_lags", values="ok", aggfunc="sum").to_string())


def main():
    buf = io.StringIO()
    with redirect_stdout(buf):
        section2(); section3(); section4(); section5(); kernel_length()
    text = buf.getvalue()
    print(text)
    (R / "summary.txt").write_text(text)


if __name__ == "__main__":
    main()
