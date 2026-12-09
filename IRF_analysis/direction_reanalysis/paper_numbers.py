"""
paper_numbers.py -- the IRF numbers quoted in the revised paper, from results/*.csv.

Section "GLM performance is consistent with differences in limb dynamics",
Figures 6 and 7, and Extended Data Table 3. Run after run_direction_analysis.py,
run_cv_vaf.py, run_irf_segments.py and run_checks.py tau. Writes
results/paper_numbers.txt and results/extended_data_table3.csv.
"""
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

import dr_common as dr

R = dr.RESULTS_DIR
H = dr.HALF_LAGS
MONKEY = {"Arthur": "AR", "Pop": "PO", "Tot": "TO", "Greyson": "GR"}
TASK = {"Arm": "Reach", "Hand": "Grasp", "Wrist": "Wrist"}
# Sessions shown as examples in Figure 6 (b: PO, c: TO, d/e: AR, f: GR).
FIG6 = [("b", "Pop_20210712", ["fds1-edc2 to index", "fdp2-lum to index"]),
        ("c", "Tot_20240119", ["fds_edc to index", "fdp_edc to index"]),
        ("d", "Arthur_CO_053", ["adl_mdl_to_pos_X", "bic_tri_to_pos_Y"]),
        ("e", "Arthur_CO_053", ["adl_mdl_to_vel_X", "bic_tri_to_vel_Y"]),
        ("f", "Greyson_20191216", ["emg_FE to pos_FE", "emg_RU to pos_RU"])]


def monkey(session):
    return MONKEY[session.split("_")[0]]


def paired_ci(a, b, n_boot=10000, seed=0):
    """Median paired difference a - b, bootstrap 95% CI and Wilcoxon p (n >= 6)."""
    d = (np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(d, size=(n_boot, d.size), replace=True), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(d).pvalue if d.size >= 6 and (d != 0).any() else np.nan
    return np.median(d), lo, hi, p, d.size


def main():
    d = pd.read_csv(R / f"direction_final_{H}lags.csv")
    cv = pd.read_csv(R / "cv_vaf.csv")
    cv = cv[cv.half_lags == H]
    d = d.merge(cv[["session", "irf", "cv_vaf"]], on=["session", "irf"])
    d["monkey"] = d.session.map(monkey)
    cv = cv.assign(monkey=cv.session.map(monkey))
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Settings: +-{H}-lag kernels; alpha over {dr.BAND_ARM_HAND[0]}-{dr.BAND_ARM_HAND[1]} Hz "
              f"(wrist {dr.BAND_WRIST[0]}-{dr.BAND_WRIST[1]} Hz), coherence >= {dr.COH_MIN}\n")

        print("== Cross-validated VAF (median over IRFs; leave-one-120-s-segment-out) ==")
        print(cv.pivot_table(index="monkey", columns="kind", values="cv_vaf", aggfunc="median").round(3).to_string())

        seg = pd.read_csv(R / "irf_segments.csv")
        u = mannwhitneyu(seg.de_pooled, seg.de_pooled_shuffled)
        print("\n== IRF repeatability (pooled energy error D_E; Extended Data Fig. 5B) ==")
        print(f"real median {seg.de_pooled.median():.2f}, shuffled median {seg.de_pooled_shuffled.median():.2f}; "
              f"Mann-Whitney U = {u.statistic:.0f}, p = {u.pvalue:.2g}, n = {len(seg)} IRFs")

        print("\n== Figure 6 example alpha (full-signal fixed-band) ==")
        idx = d.set_index(["session", "irf"])
        for panel, s, irfs in FIG6:
            print(f"  {panel} ({monkey(s)}): " + ", ".join(f"{i}: {idx.loc[(s, i), 'alpha_all']:+.2f}" for i in irfs))

        x = d[d.cv_vaf > 0.05]
        print("\n== Figure 7: alpha of IRFs with CV VAF > 0.05 ==")
        for (g, k), y in x.groupby(["segment", "kind"]):
            print(f"  {TASK[g]:5s} {k}: median {y.alpha_all.median():+.2f}, range {y.alpha_all.min():+.2f} to "
                  f"{y.alpha_all.max():+.2f}, n = {y.alpha_all.notna().sum()}")
        print("  by monkey:", {f"{m} {k}": round(v, 2) for (m, k), v in
                               x.groupby(["monkey", "kind"]).alpha_all.median().items()})

        t = pd.read_csv(R / "checks_tau.csv")
        print(f"\n== Lag tau of impulse-like IRFs (-0.5 <= alpha <= 0.3) ==\n  median {t.tau_s.median():.2f} s "
              f"(Q1 {t.tau_s.quantile(.25):.2f} s, Q3 {t.tau_s.quantile(.75):.2f} s), n = {t.tau_s.notna().sum()}")

        rows = []
        for g in ("Arm", "Hand", "Wrist"):
            for k in ("pos", "vel"):
                y = d[(d.segment == g) & (d.kind == k)]
                row = dict(task=TASK[g], output="position" if k == "pos" else "velocity", n=len(y),
                           alpha_all_median=round(y.alpha_all.median(), 2))
                for lab, a, b in (("pos_minus_neg", "alpha_pos", "alpha_neg"),
                                  ("pos_minus_control", "alpha_pos", "alpha_pos_sh"),
                                  ("neg_minus_control", "alpha_neg", "alpha_neg_sh")):
                    med, lo, hi, p, n = paired_ci(y[a], y[b])
                    row.update({lab: round(med, 2), f"{lab}_ci_low": round(lo, 2), f"{lab}_ci_high": round(hi, 2),
                                f"{lab}_p": (round(p, 3) if np.isfinite(p) else np.nan), f"{lab}_n": n})
                rows.append(row)
        table = pd.DataFrame(rows)
        table.to_csv(R / "extended_data_table3.csv", index=False)
        print("\n== Extended Data Table 3 (median paired difference [bootstrap 95% CI], Wilcoxon p) ==")
        for r in rows:
            cells = [f"{r[c]:+.2f} [{r[c + '_ci_low']:+.2f}, {r[c + '_ci_high']:+.2f}]"
                     + (f", p = {r[c + '_p']}" if np.isfinite(r[c + '_p']) else "")
                     for c in ("pos_minus_neg", "pos_minus_control", "neg_minus_control")]
            print(f"  {r['task']:5s} {r['output']:8s} n={r['n']:2d} alpha {r['alpha_all_median']:+.2f} | " + " | ".join(cells))
        print("  Bonferroni threshold for the 12 reach and grasp comparisons: p = 0.05/12 = 0.004")
    text = buf.getvalue()
    print(text)
    (R / "paper_numbers.txt").write_text(text)


if __name__ == "__main__":
    main()
