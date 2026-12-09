"""
dr_common.py -- shared settings and helpers for the direction re-analysis.

IRF analysis for the revised paper (M1 encoding during free grasp, Revision 2):
the fixed-band fractional order alpha, cross-validated VAF, and the comparison of
positive and negative velocity. Written December 2026. It reuses Anton's toolbox
(``my_signals_toolbox.py`` in the parent folder) wherever possible and does not
modify any of his files.

What differs from Anton's split analysis (``plot_IRF_segments(split_deriv=True)``):
  * conditional kernels are fit on the FULL-LENGTH masked recording, not on
    120-s segments;
  * the masked samples are NOT re-centred (``recenter=False``);
  * the kernel is +-150 lags (+-5 s) instead of +-500;
  * alpha is the coherence-weighted log|H| vs log f slope over a FIXED band,
    from a Welch transfer function computed over the full recording, instead of
    the adaptive power-law window (no clipping to +-1.5).
Everything else (masks, substitute output, ridge/normalisation/taper/kernel
low-pass, shifted-mask control) follows Anton's code.
"""
import os
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True            # keep the shared code folder free of __pycache__

import matplotlib
matplotlib.use("Agg")                     # non-interactive: all figures are written to files
import numpy as np
import pandas as pd

# Anton's toolbox lives in the parent folder.
CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR.parent))
try:                                      # tkinter is only needed for file dialogs; stub it
    import tkinter                        # noqa: F401   (e.g. on headless machines)
except ImportError:
    def _noop(*args, **kwargs):
        return None
    tk = types.ModuleType("tkinter")
    tk.filedialog = types.ModuleType("filedialog")
    tk.Tk = object
    tk.mainloop = _noop                   # matplotlib inspects these when tkinter is loaded
    tk.Misc = type("Misc", (), {"mainloop": _noop})
    sys.modules["tkinter"] = tk
    sys.modules["tkinter.filedialog"] = tk.filedialog
import my_signals_toolbox as st           # noqa: E402

# --------------------------------------------------------------------------
# Locations and settings
# --------------------------------------------------------------------------
# Folder with the *_Combined.csv files, in order of preference: the DR_DATA_DIR
# environment variable (or the --data-dir option of the run_*.py scripts), a "data"
# folder next to this code, then the lab's OneDrive location.
def _default_data_dir():
    if os.environ.get("DR_DATA_DIR"):
        return Path(os.environ["DR_DATA_DIR"])
    for p in (CODE_DIR / "data",
              Path("/Users/leemiller/Library/CloudStorage/OneDrive-NorthwesternUniversity/"
                   "Miller Limb Lab - Documents/Papers/M1 free grasp/IRF analysis/Data files")):
        if p.is_dir():
            return p
    return CODE_DIR / "data"


DATA_DIR = _default_data_dir()
RESULTS_DIR = CODE_DIR / "results"
FIG_DIR = CODE_DIR / "figures"

FS = 30.0                 # sampling rate (Hz)
SEG_LEN = 120 * 30        # Anton's 120-s segments (used for CV VAF and the checks)
N_KEEP = 30               # lags kept for display (as in Anton's code)
HALF_LAGS = 150           # recommended kernel half-width (+-5 s): one period at 0.2 Hz
RIDGE = 1e-3              # relative ridge (Anton's --relative-ridge default)
IRF_LPF = 10.0            # Hz, low-pass applied to the kernel (Anton's default)
SPLIT_LP_HZ = 2.0         # Hz, low-pass on position before taking the velocity sign

BAND_ARM_HAND = (0.2, 1.5)   # Hz, fixed alpha band for arm and hand
NPERSEG_ARM_HAND = 180       # 6-s Welch windows (0.17-Hz resolution)
BAND_WRIST = (0.05, 0.5)     # Hz, wrist-specific band (slow wrist movements)
NPERSEG_WRIST = 600          # 20-s Welch windows (0.05-Hz resolution)
COH_MIN = 0.1                # coherence threshold for frequencies used in the alpha fit
MIN_BINS = 3                 # minimum number of frequencies for an alpha estimate

# The 11 sessions analysed in Lee's movement_dynamics v6.py.
SESSIONS = [
    "Arthur_CO_053", "Arthur_CO_058", "Arthur_CO_068", "Arthur_CO_076",
    "Greyson_20191216", "Greyson_20191218",
    "Tot_20240117", "Tot_20240118", "Tot_20240119",
    "Pop_20210712", "Pop_20211105",
]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_analyses(session, data_dir=None):
    """Return the IRF analyses of one session as (irf_name, emg, output, position).

    ``position`` is the signal whose (low-passed) derivative defines the x'>0 /
    x'<0 masks; it is the position also when the output is velocity. Muscle
    pairs and signs are those of Lee's v6 code and Anton's movement_dynamics_ars
    (identical). Differences from Anton: Greyson is trimmed to 100-800 s only for
    session 20191218 (FCR changed at 100 s), as in v6; Anton trims both sessions.
    Velocity outputs are included for every subject (v6 has them for Arthur and
    Greyson only; Anton adds them for Tot and Pop).
    """
    df = pd.read_csv(Path(data_dir or DATA_DIR) / f"{session}_Combined.csv")

    def vel(p):
        return np.gradient(p, 0.033)      # same derivative as both code bases

    if session.startswith("Arthur"):
        pos_x, pos_y = -df["JA_1"].to_numpy(), -df["JA_2"].to_numpy()
        adl_mdl = df["ADl"].to_numpy() - df["MDl"].to_numpy()
        bic_tri = df["MedBiceps"].to_numpy() - df["LatTricepsLat"].to_numpy()
        return [("adl_mdl_to_pos_X", adl_mdl, pos_x, pos_x),
                ("adl_mdl_to_vel_X", adl_mdl, vel(pos_x), pos_x),
                ("bic_tri_to_pos_Y", bic_tri, pos_y, pos_y),
                ("bic_tri_to_vel_Y", bic_tri, vel(pos_y), pos_y)]

    if session.startswith("Greyson"):
        pos_fe, pos_ru = df["JA_1"].to_numpy(), df["JA_2"].to_numpy()
        fcr, fcu, ecr, ecu = (df[c].to_numpy() for c in
                              ("EMG_FCR", "EMG_FCR_U", "EMG_ECR", "EMG_ECU"))
        if "20191218" in session:         # FCR changed at 100 s in this session
            keep = slice(100 * 30, 800 * 30)
            pos_fe, pos_ru, fcr, fcu, ecr, ecu = (
                x[keep] for x in (pos_fe, pos_ru, fcr, fcu, ecr, ecu))
        emg_fe = fcr + fcu - ecr - ecu
        emg_ru = ecr + fcr - ecu - fcu
        return [("emg_FE to pos_FE", emg_fe, pos_fe, pos_fe),
                ("emg_RU to pos_RU", emg_ru, pos_ru, pos_ru),
                ("emg_FE to vel_FE", emg_fe, vel(pos_fe), pos_fe),
                ("emg_RU to vel_RU", emg_ru, vel(pos_ru), pos_ru)]

    index = df["Index_MCP_Flex_Ext"].to_numpy()
    if session.startswith("Tot"):
        edc = df["EDC1"].to_numpy()
        pairs = [("fds_edc", df["FDS1"].to_numpy() - edc),
                 ("fdp_edc", df["FDP2"].to_numpy() - edc)]
    elif session == "Pop_20210712":
        pairs = [("fds1-edc2", df["EMG_FDS1"].to_numpy() - df["EMG_EDC2"].to_numpy()),
                 ("fdp2-lum", df["EMG_FDP2"].to_numpy() - df["EMG_Lum"].to_numpy())]
    elif session == "Pop_20211105":
        pairs = [("fds1-lum", df["EMG_FDS1"].to_numpy() - df["EMG_Lum"].to_numpy()),
                 ("fdp2-lum", df["EMG_FDP2"].to_numpy() - df["EMG_Lum"].to_numpy())]
    else:
        raise ValueError(f"No analysis defined for {session}")
    return ([(f"{n} to index", e, index, index) for n, e in pairs] +
            [(f"{n} to index_vel", e, vel(index), index) for n, e in pairs])


def segment_of(irf_name):
    """'Arm', 'Wrist' or 'Hand' for an IRF name."""
    if "adl" in irf_name or "bic" in irf_name:
        return "Arm"
    return "Wrist" if irf_name.startswith("emg_") else "Hand"


def kind_of(irf_name):
    """'vel' for velocity outputs, 'pos' for position outputs."""
    return "vel" if "vel" in irf_name else "pos"


def matching_position_irf(irf_name):
    """Name of the position IRF with the same EMG input as a velocity IRF."""
    if irf_name.endswith("_vel"):
        return irf_name[:-4]
    return irf_name.replace("_to_vel_", "_to_pos_").replace(" to vel_", " to pos_")


# --------------------------------------------------------------------------
# Kernel estimation
# --------------------------------------------------------------------------
def estimate_kernel(u, y, half_lags=HALF_LAGS, rows=None, recenter=False):
    """Two-sided ridge IRF, with an optional row mask.

    Equivalent to Anton's ``TD_impulse_response`` with the settings of his
    runs (normalize=True, ridge_relative=True, ridge 1e-3, Hann taper, 10-Hz
    kernel low-pass, return_full=True; validated to machine precision), with two
    additions: ``half_lags`` sets the full kernel half-width directly
    (n_keep + n_buffer in his notation), and ``recenter`` controls whether the
    masked rows are re-centred (his code always re-centres; default here: no).

    Returns the full kernel (2*half_lags + 1 taps) in output-per-input units.
    """
    u = np.asarray(u, float) - np.mean(u)
    y = np.asarray(y, float) - np.mean(y)
    su, sy = np.std(u) or 1.0, np.std(y) or 1.0
    u, y = u / su, y / sy
    lags = np.arange(-half_lags, half_lags + 1)
    n = len(u)
    U = np.zeros((n, len(lags)))
    for j, lag in enumerate(lags):        # column j holds u[t - lag]
        if lag < 0:
            U[:lag, j] = u[-lag:]
        elif lag > 0:
            U[lag:, j] = u[:-lag]
        else:
            U[:, j] = u
    if rows is None:
        Uf, yf = U, y
    else:
        rows = np.asarray(rows, bool)
        Uf, yf = U[rows], y[rows]
        if recenter:                      # Anton's subset intercept
            Uf, yf = Uf - Uf.mean(axis=0), yf - yf.mean()
    A = Uf.T @ Uf
    p = A.shape[0]
    h = np.linalg.solve(A + RIDGE * np.trace(A) / p * np.eye(p), Uf.T @ yf)
    h = h * np.hanning(len(h))
    h = st.lpf(h, IRF_LPF, FS, 4)
    return h * sy / su


def predict(h, u, y):
    """Prediction of y from kernel h (Anton's _predict_from_irf, mean removal)."""
    return st._predict_from_irf(h, u, y, False)


def direction_masks(position):
    """Boolean masks for x'>0 and x'<0 (Anton's derivative_sign_masks, 2-Hz LP)."""
    return st.derivative_sign_masks(position, FS, lp_hz=SPLIT_LP_HZ)


def condition_masks(position):
    """Masks for the direction split and the shifted-mask controls.

    The controls roll each direction mask by half the recording length: the
    same number and run structure of samples, unrelated to movement direction.
    """
    pos_mask, neg_mask = direction_masks(position)
    half = len(position) // 2
    return {"pos": pos_mask, "neg": neg_mask,
            "pos_sh": np.roll(pos_mask, half), "neg_sh": np.roll(neg_mask, half)}


def substitute_output(y, u, h_all, h_cond):
    """Anton's substitute output y_c = y + h_c*u - h_all*u (keeps the recorded residual)."""
    return y + predict(h_cond, u, y) - predict(h_all, u, y)


# --------------------------------------------------------------------------
# Alpha estimation
# --------------------------------------------------------------------------
def fixed_band_alpha(u, y, band=BAND_ARM_HAND, nperseg=NPERSEG_ARM_HAND,
                     coh_min=COH_MIN):
    """Coherence-weighted slope of log10|H| vs log10 f over a fixed band.

    H (H1 estimator) and coherence come from Anton's
    ``empirical_transfer_function`` (Welch, Hann windows, 50% overlap). Only
    frequencies inside ``band`` with coherence >= ``coh_min`` are used; at least
    MIN_BINS are required. No clipping. Returns (alpha, n_frequencies_used).
    """
    f, _, H, coh, _ = st.empirical_transfer_function(u, y, FS, nperseg=nperseg,
                                                     coh_min=0.0)
    use = (f >= band[0]) & (f <= band[1]) & np.isfinite(H) & (coh >= coh_min)
    if use.sum() < MIN_BINS:
        return np.nan, int(use.sum())
    x, z, w = np.log10(f[use]), np.log10(np.abs(H[use])), np.sqrt(coh[use])
    X = np.column_stack([x, np.ones_like(x)]) * w[:, None]
    return float(np.linalg.lstsq(X, z * w, rcond=None)[0][0]), int(use.sum())


def adaptive_alpha(u, y):
    """Anton's alpha: adaptive power-law window, clipped to +-1.5."""
    return st.fit_fractional_tf(u, y, FS, n_hops=20, seed=0)["alpha"]


def chunk_median(fun, u, y, seg_len=SEG_LEN):
    """Median of fun(u_k, y_k) over consecutive segments (Anton's per-chunk alpha)."""
    vals = [fun(u[s:s + seg_len], y[s:s + seg_len])
            for s in range(0, len(u) - seg_len + 1, seg_len)]
    vals = np.asarray(vals, float)
    return float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan


def band_for(session):
    """(band, nperseg) used for a session: wrist-specific band for Greyson."""
    if session.startswith("Greyson"):
        return BAND_WRIST, NPERSEG_WRIST
    return BAND_ARM_HAND, NPERSEG_ARM_HAND


def parse_common_args(description, extra=None):
    """Command-line options shared by the run_*.py scripts."""
    import argparse
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data-dir", default=None, help="folder with *_Combined.csv files")
    ap.add_argument("--sessions", nargs="*", default=SESSIONS,
                    help="sessions to run (default: the 11 of movement_dynamics v6)")
    if extra:
        extra(ap)
    return ap.parse_args()


def save_csv(rows, name):
    """Write rows to results/<name>.csv and return the DataFrame."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    return df
