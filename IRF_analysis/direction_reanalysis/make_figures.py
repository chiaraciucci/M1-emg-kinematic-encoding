"""
make_figures.py -- all figures, from results/*.csv.

Paper figures: alpha_by_task_fixed_band (Figure 7), irf_examples_fig6 (Figure 6 b-f),
ed_fig5_irf_quality (Extended Data Figure 5),
arm_grasp_split_IRFs (Extended Data Figure 6), wrist_split_IRFs (Extended Data Figure 7).
The others are diagnostics from the re-analysis report.

Each figure is saved to figures/ as PNG (for the report) and PDF. The PDF keeps
text as editable text (pdf.fonttype 42) and all elements as vectors, so it can
be edited in Illustrator, Inkscape or Affinity.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

import dr_common as dr                               # noqa: E402

# House style: Arial (Helvetica if Arial is missing; Liberation Sans, a metric clone of Arial,
# on Linux machines that have neither), no frame around the axes (top and right spines off).
from matplotlib import font_manager as _fm  # noqa: E402
_available = {f.name for f in _fm.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in _available), "DejaVu Sans")
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,              # editable text in the PDF
    "font.family": "sans-serif", "font.sans-serif": [FONT],
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",                       # alpha etc. in the same font
    "axes.spines.top": False, "axes.spines.right": False,
})
COLOR = {"Arm": "#d95f02", "Hand": "#1b9e77", "Wrist": "#7570b3"}
MARKER = {"pos": "o", "vel": "^"}
R = dr.RESULTS_DIR


def save(fig, name, tight=True):
    """Save PNG and PDF. Rendered in memory first, then written in one go, which avoids
    failures when the target file is open in a viewer or being synced (OneDrive)."""
    import io
    dr.FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, bbox_inches="tight" if tight else None, dpi=150)
        (dr.FIG_DIR / f"{name}.{ext}").write_bytes(buf.getvalue())
    plt.close(fig)


def diagonal_axes(ax, lim, title, xlabel=r"$\alpha$, x' < 0"):
    ax.plot(lim, lim, "--", color="0.5", lw=1, zorder=1)
    for v in (-1, 0, 1):
        ax.axhline(v, color="0.92", lw=0.6, zorder=0)
        ax.axvline(v, color="0.92", lw=0.6, zorder=0)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_title(title, fontsize=12.5); ax.set_xlabel(xlabel)


def figure1():
    """Arm: adaptive vs fixed-band alpha for x'>0 vs x'<0 (full-signal +-500 kernels, no re-centring)."""
    art = pd.read_csv(R / "checks_artifacts.csv")
    fix = pd.read_csv(R / "checks_alpha.csv")
    fix = fix[fix.level == "conditions"]
    color = {"pos": "#d95f02", "vel": "#1f78b4"}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.4), sharex=True, sharey=True)
    lim = (-1.65, 0.75)
    for ax, (title, df, p, n) in zip(axs, [("Adaptive window (current method)", art, "full_pos", "full_neg"),
                                           ("Fixed band, 0.2–1.5 Hz", fix, "fixed_pos", "fixed_neg")]):
        diagonal_axes(ax, lim, title)
        for k in ("pos", "vel"):
            x = df[(df.segment == "Arm") & (df.kind == k)]
            ax.scatter(x[n], x[p], s=65, marker=MARKER[k], color=color[k], edgecolor="white", lw=0.6, zorder=3)
    axs[0].set_ylabel(r"$\alpha$, x' > 0")
    handles = [Line2D([], [], marker=MARKER[k], ls="", color=color[k], markersize=8, label=l)
               for k, l in (("pos", "position IRFs"), ("vel", "velocity IRFs"))]
    handles.append(Line2D([], [], ls="--", color="0.5", label="equal dynamics"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(r"Arm IRFs (Arthur, 4 sessions): positive vs. negative velocity $\alpha$", fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "arm_adaptive_vs_fixed_band")


def figure2():
    """Band choice: coherence and normalised |H| of arm and hand position IRFs (120-s segments)."""
    s = pd.read_csv(R / "checks_spectra.csv")
    s = s[(s.f > 0) & (s.f <= 6.75)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for g, x in s.groupby("segment"):
        q = x.groupby("f").coherence
        axs[0].plot(q.median().index, q.median(), color=COLOR[g], lw=2, label=g)
        axs[0].fill_between(q.median().index, q.quantile(0.25), q.quantile(0.75), color=COLOR[g], alpha=0.18)
        x = x.copy()
        ref = x[np.isclose(x.f, 1 / 3)].set_index(["session", "irf", "segment_index"]).magnitude
        x["norm"] = x.magnitude / x.set_index(["session", "irf", "segment_index"]).index.map(ref).to_numpy()
        m = x.groupby("f")["norm"].median()
        axs[1].loglog(m.index, m, color=COLOR[g], lw=2, label=g)
    axs[0].axhline(0.2, color="k", ls=":", lw=1)
    axs[0].text(6.6, 0.21, "coherence threshold 0.2 (120-s spectra)", ha="right", fontsize=8)
    axs[0].set_xscale("log"); axs[0].set_xlim(0.15, 6.75)
    axs[0].set_xlabel("Frequency (Hz)"); axs[0].set_ylabel("EMG–position coherence")
    axs[0].set_title("Coherence (median, IQR over 120-s segments)"); axs[0].legend(frameon=False)
    f = np.array([0.2, 6.75])
    axs[1].loglog(f, (f / (1 / 3)) ** -1, "k--", lw=0.8); axs[1].text(5, 0.08, "slope −1", fontsize=8)
    axs[1].set_xlim(0.15, 6.75); axs[1].set_xlabel("Frequency (Hz)")
    axs[1].set_ylabel("|H| (normalised at 0.33 Hz)"); axs[1].set_title("Position transfer function magnitude (median)")
    for ax in axs:
        ax.axvspan(*dr.BAND_ARM_HAND, color="0.85", zorder=0)
    fig.suptitle("Choosing the fixed band (shaded, 0.2–1.5 Hz): arm (Arthur) and hand (Tot, Pop) position IRFs", fontsize=12)
    fig.tight_layout()
    save(fig, "band_choice")


def figure3(half=dr.HALF_LAGS):
    """Final analysis: x'>0 vs x'<0 alpha for arm and hand."""
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    d = d[d.segment != "Wrist"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.3), sharex=True, sharey=True)
    for ax, k, title in zip(axs, ("pos", "vel"), ("Position IRFs", "Velocity IRFs")):
        diagonal_axes(ax, (-1.6, 1.1), title)
        for g in ("Arm", "Hand"):
            x = d[(d.kind == k) & (d.segment == g)]
            ax.scatter(x.alpha_neg, x.alpha_pos, s=62, marker=MARKER[k], color=COLOR[g],
                       edgecolor="white", lw=0.6, zorder=3)
    axs[0].set_ylabel(r"$\alpha$, x' > 0")
    handles = [Line2D([], [], marker="o", ls="", color=COLOR[g], markersize=8, label=g) for g in ("Arm", "Hand")]
    handles.append(Line2D([], [], ls="--", color="0.5", label="equal dynamics"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(rf"Positive vs. negative velocity $\alpha$: full signal, ±{half} lags, 0.2–1.5 Hz, coherence $\geq$ {dr.COH_MIN}",
                 fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "final_pos_vs_neg")


def figure4(half=dr.HALF_LAGS):
    """Wrist, wrist-specific band."""
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    d = d[d.segment == "Wrist"]
    c = COLOR["Wrist"]
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    diagonal_axes(ax, (-1.1, 0.7), "Wrist (Greyson, 2 sessions)\n"
                  f"0.05–0.5 Hz, 20-s windows, coherence ≥ {dr.COH_MIN}")
    for k in ("pos", "vel"):
        x = d[d.kind == k]
        ax.scatter(x.alpha_neg, x.alpha_pos, s=70, marker=MARKER[k], facecolor=c if k == "pos" else "white",
                   edgecolor=c, lw=1.4, zorder=3)
    ax.set_ylabel(r"$\alpha$, x' > 0")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label="position IRFs"),
                       Line2D([], [], marker="^", ls="", mfc="white", mec=c, label="velocity IRFs"),
                       Line2D([], [], ls="--", color="0.5", label="equal dynamics")],
              frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, "wrist_pos_vs_neg")


def paired_median_ci(a, b, n_boot=10000, seed=0):
    """Median of the paired differences a - b with a percentile bootstrap 95% CI.

    IRFs are resampled with replacement (pairs kept together). Returns
    (median, ci_low, ci_high, n).
    """
    d = (np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    if d.size < 2:
        return np.nan, np.nan, np.nan, int(d.size)
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(d, size=(n_boot, d.size), replace=True), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(np.median(d)), float(lo), float(hi), int(d.size)


CI_ROWS = []          # collected by violins(), written to results/direction_paired_ci.csv


def violins(segments, kind, name, band_label, half=dr.HALF_LAGS, show_distribution=True,
            ylim_kinds=None, ymin=None):
    """Connected plot of x'>0, all samples and x'<0, one panel per segment.

    Grey lines join the three values of each IRF; black bars are medians. With
    ``show_distribution`` the columns also get a violin and a box spanning the
    interquartile range (used for arm and hand; omitted for the 4 wrist IRFs).
    Each panel is annotated with the median paired difference x'>0 - x'<0 and
    its bootstrap 95% CI. ``ylim_kinds`` (e.g. ("pos", "vel")) sets the y-limits from
    those output kinds together, so the position and velocity figures share one scale;
    ``ymin`` fixes the lower limit.
    """
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    cols = ["alpha_pos", "alpha_all", "alpha_neg"]
    labels = ["x' > 0", "all samples", "x' < 0"]
    fig, axs = plt.subplots(1, len(segments), figsize=(5 * len(segments), 5.3), sharey=True, squeeze=False)
    axs = axs[0]
    rng = np.random.default_rng(3)
    for ax, g in zip(axs, segments):
        x = d[(d.segment == g) & (d.kind == kind)]
        data = [x[c].dropna().to_numpy() for c in cols]
        if show_distribution:
            vp = ax.violinplot(data, positions=range(3), widths=0.7, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(COLOR[g]); body.set_edgecolor(COLOR[g]); body.set_alpha(0.18)
            for i, v in enumerate(data):          # interquartile-range box
                q1, q3 = np.percentile(v, [25, 75])
                ax.add_patch(plt.Rectangle((i - 0.09, q1), 0.18, q3 - q1, fill=False,
                                           ec="0.15", lw=1.1, zorder=4))
        for i, v in enumerate(data):              # median bar
            ax.plot([i - 0.18, i + 0.18], [np.median(v)] * 2, color="k", lw=2.2, zorder=5)
        for _, r in x.iterrows():                 # one line per IRF
            xs = np.arange(3) + rng.uniform(-0.06, 0.06)
            ys = r[cols].to_numpy(float)
            ok = np.isfinite(ys)
            ax.plot(xs[ok], ys[ok], color="0.55", lw=0.9, zorder=2)
            ax.scatter(xs[ok], ys[ok], s=34, color=COLOR[g], edgecolor="white", lw=0.5, zorder=3)
        med, lo, hi, n = paired_median_ci(x.alpha_pos, x.alpha_neg)
        CI_ROWS.append(dict(segment=g, kind=kind, band=band_label, half_lags=half,
                            median_diff=med, ci_low=lo, ci_high=hi, n=n))
        ax.text(0.5, -0.13, f"x' > 0 minus x' < 0: {med:+.2f}  [95% CI {lo:+.2f}, {hi:+.2f}], n = {n}",
                transform=ax.transAxes, ha="center", va="top", fontsize=9)   # below the axis
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(f"{g} {'velocity' if kind == 'vel' else 'position'} IRFs (n = {len(x)})", fontsize=12.5)
        ax.grid(axis="y", color="0.93"); ax.set_axisbelow(True)
    # Shared y-limits from all plotted values, with room at the bottom for the annotation.
    vals = d[d.segment.isin(segments) & d.kind.isin(ylim_kinds or (kind,))][cols].to_numpy(float)
    lo_y, hi_y = np.nanmin(vals), np.nanmax(vals)
    pad = 0.06 * (hi_y - lo_y)
    axs[0].set_ylim(lo_y - pad if ymin is None else ymin, hi_y + pad)
    axs[0].set_ylabel(rf"$\alpha$ (fixed band {band_label})")
    what = "bar = median, box = interquartile range" if show_distribution else "bar = median"
    title = rf"IRF shape by movement direction: full signal, ±{half} lags; {what}"
    if len(segments) == 1:                        # wrap the title for a single panel
        title = title.replace(": ", ":\n", 1)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    save(fig, name)


def figure5(kind="vel"):
    """Arm and hand, 0.2-1.5 Hz; position and velocity figures share the y-axis."""
    violins(("Arm", "Hand"), kind, f"{kind}_direction_violins_arm_hand", "0.2–1.5 Hz",
            ylim_kinds=("pos", "vel"), ymin=-1.5)


def figure6(kind="vel"):
    """Wrist, 0.05-0.5 Hz band (not comparable with arm/hand alpha); points only; shared y-axis."""
    violins(("Wrist",), kind, f"{kind}_direction_wrist", "0.05–0.5 Hz", show_distribution=False,
            ylim_kinds=("pos", "vel"))


MONKEY = {"Arthur": "AR", "Pop": "PO", "Tot": "TO", "Greyson": "GR"}
# Monkey colours of the paper's Figure 7.
MONKEY_COLOR = {"PO": "#e8641b", "TO": "#f8b765", "GR": "#b3a6d4", "AR": "#5aad87"}


def fmt(v):
    """Signed 2-decimal number without a '-0.00'."""
    v = round(float(v), 2)
    return f"{(0.0 if v == 0 else v):+.2f}"


def add_shift_control(ax, x, kind):
    """Shifted-mask control: open symbol (same shape as the data) at the control median,
    just right of each direction column, and a second annotation line with the paired
    differences direction minus control. Returns the annotation text."""
    marker = "o" if kind == "pos" else "s"
    parts = []
    for i, (col, ctl, lab) in enumerate((("alpha_pos", "alpha_pos_sh", "x' > 0"),
                                         ("alpha_neg", "alpha_neg_sh", "x' < 0"))):
        pos = 0 if i == 0 else 2
        ax.scatter(pos + 0.3, x[ctl].median(), s=30, marker=marker, facecolor="none",
                   edgecolor="0.15", lw=0.9, zorder=6)
        med, lo, hi, _ = paired_median_ci(x[col], x[ctl])
        parts.append(f"{lab} {fmt(med)} [{fmt(lo)}, {fmt(hi)}]")
    return "minus shifted control: " + ";  ".join(parts)


def control_legend_handle(kind="pos"):
    return Line2D([], [], marker="o" if kind == "pos" else "s", ls="", mfc="none", mec="0.15",
                  mew=0.9, markersize=5.5, label="shifted control (median)")


def figure7(half=dr.HALF_LAGS):
    """Composite figure for the paper: reach (arm) and grasp (hand) IRFs, position and velocity.

    Same conventions as the Illustrator version ("Arm Grasp Split IRFs"): columns are the
    reach and grasp tasks, rows position and velocity, shared y-axis, dashed line at
    alpha = 0, violins with interquartile-range boxes and median bars, one connected line
    per IRF, paired-difference annotation below each panel. Points are coloured by monkey;
    horizontal reference lines are dotted. Open symbols mark the shifted-mask control
    medians, with direction-minus-control differences on the second annotation line.
    """
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    d["monkey"] = d.session.str.split("_").str[0].map(MONKEY)
    cols = ["alpha_pos", "alpha_all", "alpha_neg"]
    labels = ["x' > 0", "all samples", "x' < 0"]
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.9), sharey=True)
    rng = np.random.default_rng(3)
    for r, kind in enumerate(("pos", "vel")):
        for c, seg in enumerate(("Arm", "Hand")):
            ax = axs[r, c]
            x = d[(d.segment == seg) & (d.kind == kind)]
            data = [x[col].dropna().to_numpy() for col in cols]
            vp = ax.violinplot(data, positions=range(3), widths=0.75, showextrema=False)
            for body in vp["bodies"]:
                # grasp violins in neutral grey so both monkeys' colours stand out
                body.set_facecolor(MONKEY_COLOR["AR"] if seg == "Arm" else "0.55")
                body.set_edgecolor("none"); body.set_alpha(0.18)
            for i, v in enumerate(data):
                q1, q3 = np.percentile(v, [25, 75])
                ax.add_patch(plt.Rectangle((i - 0.09, q1), 0.18, q3 - q1, fill=False, ec="0.15", lw=0.8, zorder=4))
                ax.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, color="k", lw=1.8, zorder=5)
            for _, row in x.iterrows():
                xs = np.arange(3) + rng.uniform(-0.06, 0.06)
                ys = row[cols].to_numpy(float)
                ok = np.isfinite(ys)
                ax.plot(xs[ok], ys[ok], color="0.6", lw=0.6, zorder=2)
                ax.scatter(xs[ok], ys[ok], s=22, marker="o" if kind == "pos" else "s",   # as in alpha figure (0.7x diameter of s=44)
                           color=MONKEY_COLOR[row.monkey], edgecolor="white",
                           lw=0.3, zorder=3)
            for yv in (-1.0, -0.5, 0.5, 1.0):        # dotted reference lines
                ax.axhline(yv, color="0.6", lw=0.5, ls=(0, (1, 2)), zorder=0)
            ax.axhline(0, color="k", lw=0.8, ls="--", zorder=1)
            med, lo, hi, n = paired_median_ci(x.alpha_pos, x.alpha_neg)
            ctl = add_shift_control(ax, x, kind)
            ax.text(0.5, -0.17, f"x' > 0 minus x' < 0: {med:+.2f}  [95% CI {lo:+.2f}, {hi:+.2f}], n = {n}\n{ctl}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.0, linespacing=1.4)
            ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_xlim(-0.6, 2.75); ax.set_ylim(-1.5, 1.5)
            ax.set_yticks(np.arange(-1.5, 1.51, 0.5))
            ax.tick_params(labelsize=7.5)
            ax.text(-0.13 if c == 0 else -0.05, 1.04, "ABCD"[2 * r + c], transform=ax.transAxes,
                    fontsize=13, va="bottom", ha="right")
            if c == 0:
                ax.set_ylabel(r"$\alpha$ (fixed band 0.2–1.5 Hz)", fontsize=7.5)
                ax.text(-0.32, 0.5, "Position" if kind == "pos" else "Velocity", transform=ax.transAxes,
                        rotation=90, va="center", ha="center", fontsize=11)
            if r == 0:
                ax.set_title("Reach task" if seg == "Arm" else "Grasp task", fontsize=11)
    # monkey legend (grasp panel) and reach monkey label
    axs[0, 1].legend(handles=[Line2D([], [], marker="o", ls="", color=MONKEY_COLOR[m], markersize=6, label=m)
                              for m in ("PO", "TO")], frameon=False, fontsize=7, loc="upper right",
                     handletextpad=0.2, borderaxespad=0.2)
    axs[0, 0].legend(handles=[Line2D([], [], marker="o", ls="", color=MONKEY_COLOR["AR"], markersize=6, label="AR"),
                              control_legend_handle("pos")],
                     frameon=False, fontsize=7, loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(h_pad=3.0, w_pad=1.0)
    save(fig, "arm_grasp_split_IRFs")


def figure8(half=dr.HALF_LAGS):
    """Wrist companion to figure7: position (A) and velocity (B), 0.05-0.5 Hz band.

    Same conventions as figure7 (dotted reference lines, dashed alpha = 0, median bars,
    one connected line per IRF, paired-difference annotation), with the layout of the
    Illustrator version ("Wrist Split IRFs"). With n = 4 the violins and IQR boxes are
    omitted.
    """
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    d = d[d.segment == "Wrist"]
    cols = ["alpha_pos", "alpha_all", "alpha_neg"]
    labels = ["x' > 0", "all samples", "x' < 0"]
    fig, axs = plt.subplots(2, 1, figsize=(3.3, 5.9), sharey=True)
    rng = np.random.default_rng(3)
    for r, (ax, kind) in enumerate(zip(axs, ("pos", "vel"))):
        x = d[d.kind == kind]
        for i, col in enumerate(cols):
            ax.plot([i - 0.2, i + 0.2], [x[col].median()] * 2, color="k", lw=1.8, zorder=5)
        for _, row in x.iterrows():
            xs = np.arange(3) + rng.uniform(-0.06, 0.06)
            ys = row[cols].to_numpy(float)
            ax.plot(xs, ys, color="0.6", lw=0.6, zorder=2)
            ax.scatter(xs, ys, s=22, marker="o" if kind == "pos" else "s", color=MONKEY_COLOR["GR"],
                       edgecolor="white", lw=0.3, zorder=3)
        for yv in (-1.0, -0.8, -0.6, -0.4, -0.2, 0.2, 0.4):
            ax.axhline(yv, color="0.6", lw=0.5, ls=(0, (1, 2)), zorder=0)
        ax.axhline(0, color="k", lw=0.8, ls="--", zorder=1)
        med, lo, hi, n = paired_median_ci(x.alpha_pos, x.alpha_neg)
        ctl = add_shift_control(ax, x, kind)
        ax.text(0.5, -0.17, f"x' > 0 minus x' < 0: {med:+.2f}  [95% CI {lo:+.2f}, {hi:+.2f}], n = {n}\n{ctl}",
                transform=ax.transAxes, ha="center", va="top", fontsize=5.5, linespacing=1.4)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_xlim(-0.6, 2.75); ax.set_ylim(-1.05, 0.55)
        ax.tick_params(labelsize=7.5)
        ax.set_ylabel(r"$\alpha$ (fixed band 0.05–0.5 Hz)", fontsize=7.5)
        ax.text(-0.36, 0.5, "Position" if kind == "pos" else "Velocity", transform=ax.transAxes,
                rotation=90, va="center", ha="center", fontsize=11)
        ax.text(-0.2, 1.04, "AB"[r], transform=ax.transAxes, fontsize=13, va="bottom", ha="right")
    axs[0].set_title("Wrist task", fontsize=11)
    axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color=MONKEY_COLOR["GR"], markersize=6, label="GR"),
                           control_legend_handle("pos")],
                  frameon=False, fontsize=7, loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(h_pad=3.0)
    save(fig, "wrist_split_IRFs")


def figure9(half=dr.HALF_LAGS, cv_min=0.05):
    """Replacement for the paper's Figure 7 with the fixed-band alpha.

    One point per IRF: position (circles) and velocity (squares), coloured by monkey,
    dashed lines joining the two outputs of the same session and muscle pair. Points are
    the full-signal fixed-band alpha (final analysis); whiskers span Q1-Q3 of the
    per-120-s-segment fixed-band alpha (run_checks.py segalpha). Thick bars are the median
    of each column. As in the paper, only IRFs with cross-validated VAF > cv_min are shown.
    Reach and grasp use 0.2-1.5 Hz; the wrist uses 0.05-0.5 Hz.
    """
    d = pd.read_csv(R / f"direction_final_{half}lags.csv")
    cv = pd.read_csv(R / "cv_vaf.csv")
    cv = cv[cv.half_lags == half][["session", "irf", "cv_vaf"]]
    seg = pd.read_csv(R / "checks_segalpha.csv").groupby(["session", "irf"]).alpha
    q = pd.DataFrame({"q1": seg.quantile(0.25), "q3": seg.quantile(0.75)}).reset_index()
    d = d.merge(cv, on=["session", "irf"]).merge(q, on=["session", "irf"], how="left")
    d["monkey"] = d.session.str.split("_").str[0].map(MONKEY)
    d["pair"] = d.irf.map(lambda n: dr.matching_position_irf(n) if dr.kind_of(n) == "vel" else n)
    d = d[d.cv_vaf > cv_min]
    panels = [("Arm", "Reach", ["AR"]), ("Wrist", "Wrist", ["GR"]), ("Hand", "Grasp", ["PO", "TO"])]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.0), sharey=True)
    rng = np.random.default_rng(5)
    for k, (ax, (segname, title, monkeys)) in enumerate(zip(axs, panels)):
        x = d[d.segment == segname].copy()
        x["xpos"] = x.kind.map({"pos": 0.0, "vel": 1.0}) + rng.uniform(-0.12, 0.12, len(x))
        ax.axhspan(-0.5, 0.5, color="0.94", zorder=0)            # passthrough region
        for (_, _), g in x.groupby(["session", "pair"]):         # dashed line: same session and pair
            if len(g) == 2:
                g = g.sort_values("xpos")
                ax.plot(g.xpos, g.alpha_all, ls="--", color="k", lw=0.7, zorder=2)
        for _, r in x.iterrows():
            if np.isfinite(r.q1):
                ax.plot([r.xpos] * 2, [r.q1, r.q3], color="0.65", lw=0.7, zorder=1)
            ax.scatter(r.xpos, r.alpha_all, s=30, marker="o" if r.kind == "pos" else "s",
                       color=MONKEY_COLOR[r.monkey], edgecolor="none", zorder=3)
        for xc, kind in ((0, "pos"), (1, "vel")):
            v = x[x.kind == kind].alpha_all
            if len(v):
                ax.plot([xc - 0.25, xc + 0.25], [v.median()] * 2, color="0.35", lw=2.2, zorder=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Position", "Velocity"])
        ax.set_xlim(-0.5, 1.5); ax.set_ylim(-1.6, 1.6)
        ax.set_title(title + (" (0.05–0.5 Hz)" if segname == "Wrist" else ""), fontsize=10)
        ax.text(-0.04 if k else -0.22, 1.02, "abc"[k], transform=ax.transAxes, fontsize=12,
                fontweight="bold", ha="right", va="bottom")
        if k:
            ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axs[0].set_ylabel(r"Fractional order $\alpha$")
    for ylab, yv in (("Differential", 1.05), ("Passthrough", 0.0), ("Integral", -1.05)):
        axs[2].text(1.6, yv, ylab, rotation=270, va="center", ha="left", fontsize=9)
    axs[0].legend(handles=[Line2D([], [], marker="s", ls="", color=MONKEY_COLOR[m], markersize=6, label=m)
                           for m in ("PO", "TO", "GR", "AR")], frameon=False, fontsize=8,
                  loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    save(fig, "alpha_by_task_fixed_band")


def figure_irf_examples(half=dr.HALF_LAGS):
    """Figure 6 b-f: example mean IRFs (+-1 s) with their fixed-band alpha.

    Mean of the 120-s segment IRFs from run_irf_segments.py (+-150-lag kernels),
    each scaled to unit peak magnitude. Panel a (synthetic IRFs) is not reproduced here.
    """
    m = pd.read_csv(R / "irf_segments_mean_irfs.csv")
    a = pd.read_csv(R / f"direction_final_{half}lags.csv").set_index(["session", "irf"]).alpha_all
    panels = [("b", "Grasp (PO)", "Pop_20210712", [("fds1-edc2 to index", "FDS-EDC -> Index F/E", "#a0461a"),
                                                     ("fdp2-lum to index", "FDP-LUM -> Index F/E", "#e8641b")]),
              ("c", "Grasp (TO)", "Tot_20240119", [("fds_edc to index", "FDS-EDC -> Index F/E", "#e8641b"),
                                                     ("fdp_edc to index", "FDP-EDC -> Index F/E", "#f8b765")]),
              ("d", "Reach (AR)", "Arthur_CO_053", [("adl_mdl_to_pos_X", "ADl-MDl -> Hand X", "#2f7d5c"),
                                                      ("bic_tri_to_pos_Y", "Bic-Tri -> Hand Y", "#7cc4a4")]),
              ("e", "Reach (AR)", "Arthur_CO_053", [("adl_mdl_to_vel_X", "ADl-MDl -> Hand Ẋ", "#2f7d5c"),
                                                      ("bic_tri_to_vel_Y", "Bic-Tri -> Hand Ẏ", "#7cc4a4")]),
              ("f", "Wrist (GR)", "Greyson_20191216", [("emg_FE to pos_FE", "Flx-Ext -> Wrist F/E", "#b3a6d4"),
                                                         ("emg_RU to pos_RU", "R-U -> Wrist R/U", "#5e4f9a")])]
    layout = {"b": (1, 0), "c": (2, 0), "d": (0, 1), "e": (1, 1), "f": (2, 1)}
    fig, axs = plt.subplots(3, 2, figsize=(7.0, 6.5))
    axs[0, 0].axis("off")                      # panel a (synthetic examples) is drawn separately
    for letter, title, session, traces in panels:
        ax = axs[layout[letter]]
        lines = []
        for irf, label, color in traces:
            t = m[(m.session == session) & (m.irf == irf)]
            h = t.h.to_numpy() / np.max(np.abs(t.h))
            ax.plot(t.lag_s, h, color=color, lw=1.6, label=label)
            lines.append(rf"$\alpha$ = {a.loc[(session, irf)]:.2f}")
        ax.text(0.98, 0.95, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", handlelength=1.5)
        ax.set_title(title, fontsize=10, loc="left")
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")
        ax.set_xlim(-1, 1); ax.set_xticks([-1, 0, 1]); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if letter in ("c", "f"):
            ax.set_xlabel("Lag (s)")
    fig.tight_layout()
    save(fig, "irf_examples_fig6")


def figure_ed5():
    """Extended Data Figure 5, matching the layout of the Illustrator original
    ("Multi-segment IRFs summary v5", 450.6 x 425 pt).

    A: median leave-one-120-s-segment-out CV VAF per IRF, by monkey, position (blue) and
    velocity (orange); black bar = median, band = IQR, red dashed line = 0.05 threshold used
    for Figure 7. B: pooled dispersion index (normalised energy error, Delta E) per IRF for the
    data and the time-shuffled null. C-G: the 120-s segment IRFs (light blue) and their mean
    (black) for the examples of Figure 6, with Delta E. +-150-lag kernels (run_irf_segments.py).
    Panel positions, tick marks, symbol sizes and line weights follow the original.
    """
    from matplotlib.ticker import MultipleLocator
    seg = pd.read_csv(R / "irf_segments.csv")
    segirf = pd.read_csv(R / "irf_segments_segment_irfs.csv")
    mean = pd.read_csv(R / "irf_segments_mean_irfs.csv")
    seg["monkey"] = seg.session.str.split("_").str[0].map(MONKEY)
    rng = np.random.default_rng(4)
    W, H = 450.6, 425.0                                  # original page size, points
    fig = plt.figure(figsize=(W / 72, H / 72))
    # Axes rectangles [left, bottom, width, height] (fractions of the page), measured from
    # the original.
    rect = {"A": [0.069, 0.718, 0.219, 0.240], "B": [0.394, 0.712, 0.112, 0.245],
            "C": [0.530, 0.715, 0.438, 0.256], "D": [0.039, 0.403, 0.438, 0.241],
            "E": [0.531, 0.403, 0.437, 0.241], "F": [0.039, 0.076, 0.438, 0.252],
            "G": [0.531, 0.076, 0.437, 0.252]}
    letter_xy = {"A": (0.010, 0.968), "B": (0.308, 0.968), "C": (0.470, 0.968), "D": (0.004, 0.648),
                 "E": (0.481, 0.648), "F": (0.004, 0.330), "G": (0.481, 0.330)}
    tick = dict(direction="out", length=3.5, width=0.8, labelsize=8)
    minor = dict(which="minor", direction="out", length=2.0, width=0.6)

    def style(ax):
        for sp in ("left", "bottom"):
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(**tick)

    def band(ax, x0, v, color, half, dot, alpha=1.0):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((x0 - half, q1), 2 * half, q3 - q1, color=color, alpha=0.15, lw=0, zorder=0))
        ax.plot([x0 - half, x0 + half], [med] * 2, color="k", lw=0.6, zorder=3)
        ax.scatter(x0 + rng.uniform(-0.8 * half, 0.8 * half, v.size), v, s=dot, color=color,
                   alpha=alpha, edgecolor="none", zorder=2)

    # A: cross-validated VAF
    a = fig.add_axes(rect["A"]); style(a)
    for i, m in enumerate(["AR", "GR", "PO", "TO"]):
        x = seg[seg.monkey == m]
        band(a, i - 0.2, x[x.kind == "pos"].cv_vaf, "#1f77b4", 0.15, 7, 0.8)
        band(a, i + 0.2, x[x.kind == "vel"].cv_vaf, "#ff7f0e", 0.15, 7, 0.8)
    a.axhline(0.05, color="red", ls=(0, (3, 2)), lw=0.6, zorder=4)
    a.axhline(0, color="0.75", lw=0.6, zorder=0)
    a.set_xticks(range(4)); a.set_xticklabels(["Ar", "Gr", "Po", "To"])
    a.set_xlim(-0.55, 3.45); a.set_ylim(-0.01, 0.58)
    a.yaxis.set_major_locator(MultipleLocator(0.1))
    a.set_ylabel("Cross-validated VAF", fontsize=8.5)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color="#1f77b4", markersize=2.8, label="Position"),
                      Line2D([], [], marker="o", ls="", color="#ff7f0e", markersize=2.8, label="Velocity")],
             frameon=False, fontsize=6.5, loc="upper right", handletextpad=0.0, borderaxespad=0.6,
             labelspacing=0.15)
    # B: dispersion index (spines offset as in the original)
    b = fig.add_axes(rect["B"]); style(b)
    band(b, 0, seg.de_pooled, "0.15", 0.36, 8, 0.75)
    band(b, 1, seg.de_pooled_shuffled, "0.65", 0.36, 8, 0.75)
    b.set_xticks([0, 1]); b.set_xticklabels(["Data", "Null"]); b.set_xlim(-0.55, 1.55)
    b.set_ylim(0, 2.15)
    b.yaxis.set_major_locator(MultipleLocator(0.5)); b.yaxis.set_minor_locator(MultipleLocator(0.25))
    b.tick_params(axis="y", **minor)
    b.spines["left"].set_position(("outward", 4)); b.spines["bottom"].set_position(("outward", 4))
    b.set_ylabel("Dispersion index", fontsize=8.5)

    # C-G: segment IRFs for the Figure 6 examples
    examples = [("C", "Arthur_CO_053", "adl_mdl_to_pos_X", "ADl-MDl -> Hand X"),
                ("D", "Pop_20210712", "fds1-edc2 to index", "FDS-EDC -> Index F/E"),
                ("E", "Arthur_CO_053", "adl_mdl_to_vel_X", "ADl-MDl -> Hand Ẋ"),
                ("F", "Tot_20240119", "fdp_edc to index", "FDP-EDC -> Index F/E"),
                ("G", "Greyson_20191216", "emg_FE to pos_FE", "Flx-Ext -> Wrist F/E")]
    for letter, session, irf, label in examples:
        ax = fig.add_axes(rect[letter]); style(ax)
        for _, g in segirf[(segirf.session == session) & (segirf.irf == irf)].groupby("segment_index"):
            ax.plot(g.lag_s, g.h, color="#9ab9d9", lw=0.6, alpha=0.85)
        mm = mean[(mean.session == session) & (mean.irf == irf)]
        ax.plot(mm.lag_s, mm.h, color="#1a1a1a", lw=1.2)
        de = seg[(seg.session == session) & (seg.irf == irf)].de_pooled.iloc[0]
        ax.text(0.07, 0.92, label, transform=ax.transAxes, fontsize=8.5, va="top")
        ax.text(0.07, 0.76, f"ΔE = {de:.2f}", transform=ax.transAxes, fontsize=8.5, va="top")
        tag = f"{session[:2]}_{session.split('_', 1)[1]}_{irf.replace('_to_', ' -> ').replace(' to ', ' -> ')}"
        bottom = letter in ("F", "G")
        ax.text(0.02, -0.17 if bottom else -0.07, tag, transform=ax.transAxes, fontsize=5, va="top")
        ax.set_xlim(-1, 1); ax.set_yticks([])
        ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_minor_locator(MultipleLocator(0.1))
        ax.tick_params(axis="x", **minor)
        if bottom:
            ax.set_xlabel("Lag (s)", fontsize=8.5, labelpad=1)
        else:
            ax.set_xticklabels([])
    for letter, (x, y) in letter_xy.items():
        fig.text(x, y, letter, fontsize=15, ha="left", va="top")
    save(fig, "ed_fig5_irf_quality", tight=False)        # keep the original page size


if __name__ == "__main__":
    import sys
    # Paper figures (need only the outputs of the paper steps in run_all.py).
    figure9()                 # Figure 7: alpha by task (alpha_by_task_fixed_band)
    figure_irf_examples()     # Figure 6 b-f (irf_examples_fig6)
    figure7()                 # Extended Data Figure 6 (arm_grasp_split_IRFs)
    figure8()                 # Extended Data Figure 7 (wrist_split_IRFs)
    figure_ed5()              # Extended Data Figure 5 (ed_fig5_irf_quality)
    if "--paper-only" not in sys.argv:
        # Diagnostic figures from the re-analysis report (need run_checks.py outputs).
        figure1(); figure2(); figure3(); figure4()
        for k in ("vel", "pos"):
            figure5(k); figure6(k)
        pd.DataFrame(CI_ROWS).to_csv(R / "direction_paired_ci.csv", index=False)
    print("figures written to", dr.FIG_DIR)
