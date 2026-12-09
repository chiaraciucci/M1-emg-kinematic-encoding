#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 25 13:44:46 2024

@author: leemiller
"""


import tkinter as tk
from tkinter import filedialog

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import welch, csd, coherence
from scipy.interpolate import splrep, splev
from scipy.linalg import toeplitz
from scipy.optimize import basinhopping
from scipy.stats import mannwhitneyu
from pathlib import Path
import matplotlib as mpl


def _mwu_p(a, b):
    """Two-sided Mann-Whitney U p-value between two samples (NaNs dropped)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 1 or b.size < 1:
        return np.nan
    try:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        return float(p)
    except Exception:
        return np.nan


def _p_str(p):
    """Format a p-value to a 0.001 resolution (``p<0.001`` below that)."""
    if not np.isfinite(p):
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def _save_fig(fig, pdf_path, save_pdf=True, save_png=None):
    """Save a figure as a PDF and/or a matching PNG.

    ``save_png`` defaults to ``None``, meaning "follow ``save_pdf``" -- a PNG is
    written alongside each saved PDF (the original behaviour). Pass an explicit
    ``True``/``False`` to control PNG output independently of the PDF (e.g. PNG
    only, or PDF only). Saving is skipped entirely when both are off.
    """
    if save_png is None:
        save_png = save_pdf
    if not save_pdf and not save_png:
        return
    pdf_path = Path(pdf_path).with_suffix(".pdf")
    if save_pdf:
        fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        print(f"Saved PDF: {pdf_path}")
    if save_png:
        png_path = pdf_path.with_suffix(".png")
        fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved PNG: {png_path}")


# ===========================================================================
# Fractional-order transfer-function model (see guide_one_function.md)
#
#   H_alpha(s) = G * exp(-s*tau) * ((s + w_L)/w_0)^alpha * (1 + s/w_H)^(-m)
#
# The fractional exponent ``alpha`` classifies the x -> y relationship on a
# continuous scale: alpha < 0 integral-like, alpha ~ 0 pass-through, alpha > 0
# derivative-like. The model is fit in the frequency domain to the empirical
# transfer function H_hat(w) = S_yx(w)/S_xx(w) (Welch cross-spectrum) and then
# validated in the time domain by reconstructing h_alpha(t) and convolving it
# with the input.
# ===========================================================================


def empirical_transfer_function(u, y, samp_rate, nperseg=None, coh_min=0.2,
                                detrend='constant'):
    """Welch empirical transfer function and coherence between input and output.

    Estimates ``H_hat(w) = S_yx(w) / S_xx(w)`` (the H1 estimator) together with
    the magnitude-squared coherence, using Welch averaging so several spectral
    segments are combined. ``u`` is the input/reference signal and ``y`` the
    output/response signal.

    Convention (verified against a pure-delay signal): scipy's
    ``csd(u, y) == <conj(U) Y>`` so ``H = csd(u, y) / welch(u)`` reproduces
    ``Y = H U`` with a phase of ``-w*tau`` for an output that lags the input.

    Returns
    -------
    f : ndarray
        Frequency axis in Hz.
    omega : ndarray
        Angular frequency ``2*pi*f`` in rad/s.
    H_emp : ndarray (complex)
        Empirical transfer function.
    coh : ndarray
        Magnitude-squared coherence in [0, 1].
    band : ndarray (bool)
        Mask selecting the reliable frequencies to fit (``f > 0`` and
        ``coh >= coh_min``).
    """
    u = np.asarray(u, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if len(u) != len(y):
        raise ValueError("u and y must have the same length")

    if nperseg is None:
        # Aim for ~20 Welch segments (>=64 points), so the spectra are averaged
        # but low frequencies are still resolved.
        nperseg = int(np.clip(len(u) // 20, 64, len(u)))

    f, Sxx = welch(u, samp_rate, nperseg=nperseg, detrend=detrend)
    _, Syx = csd(u, y, samp_rate, nperseg=nperseg, detrend=detrend)
    _, coh = coherence(u, y, samp_rate, nperseg=nperseg, detrend=detrend)

    with np.errstate(divide='ignore', invalid='ignore'):
        H_emp = Syx / Sxx

    omega = 2.0 * np.pi * f
    band = (f > 0) & np.isfinite(H_emp) & (coh >= coh_min)
    return f, omega, H_emp, coh, band


def fractional_tf_model(omega, G, tau, alpha, omega_L, omega_0, omega_H, m=1.0):
    """Evaluate the fractional-order transfer function on the imaginary axis.

        H_alpha(i*w) = G * exp(-i*w*tau)
                       * ((i*w + w_L)/w_0)^alpha
                       * (1 + i*w/w_H)^(-m)

    ``omega`` is angular frequency (rad/s). Fractional powers use NumPy's
    principal branch, which is well defined here because ``i*w + w_L`` and
    ``1 + i*w/w_H`` stay in the right half plane for ``w >= 0``.
    """
    s = 1j * np.asarray(omega, dtype=float)
    return (G * np.exp(-s * tau)
            * ((s + omega_L) / omega_0) ** alpha
            * (1.0 + s / omega_H) ** (-m))


def estimate_alpha_powerlaw(f, mag, min_span_dec=0.5, min_points=5, span_power=1.0):
    """Estimate the fractional order ``alpha`` from the empirical ``|H(f)|``.

    Finds the widest log-frequency window that is also closest to a straight line
    in ``log10|H|`` vs ``log10 f`` (a pure power law). For every contiguous window
    of the sorted positive-frequency samples whose log-frequency span is at least
    ``min_span_dec`` decades (and that has at least ``min_points`` samples, so the
    RMSE is meaningful and a 2-point window cannot score a perfect J=0), the line
    ``log10|H| = a + b*log10 f`` is fit and scored by::

        J = RMSE(log10|H|) / (span in decades) ** span_power

    which rewards a wide span but penalises deviation from a power law. The window
    with the smallest ``J`` is chosen; this favours the widest region that is also
    close to a pure power law.

    ``span_power`` relaxes the linearity requirement: at 1.0 (default) span and
    linearity trade off one-for-one; larger values (e.g. 1.5-2) weight the span
    more, so a wider window can win even when it deviates more from a straight
    line (a less strict power law).

    The returned ``alpha`` is the slope ``b`` itself, matching this toolbox's
    fractional model ``|H| ~ omega**alpha`` (so an integral-like, falling |H| gives
    alpha < 0 and a derivative-like, rising |H| gives alpha > 0, consistent with
    ``fractional_tf_model``, ``classify_alpha`` and the joint fit's ``alpha0``
    seed). Note this is the negative of the generic "roll-off exponent" ``-b``.

    Returns
    -------
    alpha : float        slope ``b`` of the best window (NaN if none qualifies)
    f_lo, f_hi : float   the chosen window's frequency bounds in Hz (NaN if none)
    """
    f = np.asarray(f, dtype=float).ravel()
    mag = np.asarray(mag, dtype=float).ravel()
    ok = (f > 0) & np.isfinite(f) & np.isfinite(mag) & (mag > 0)
    f, mag = f[ok], mag[ok]
    min_points = max(3, int(min_points))
    if f.size < min_points:
        return np.nan, np.nan, np.nan

    order = np.argsort(f)
    fs = f[order]
    x = np.log10(fs)
    yv = np.log10(mag[order])
    n = x.size

    # Prefix sums for O(1) least-squares line fits over any window [i, j].
    cx = np.concatenate([[0.0], np.cumsum(x)])
    cy = np.concatenate([[0.0], np.cumsum(yv)])
    cxx = np.concatenate([[0.0], np.cumsum(x * x)])
    cxy = np.concatenate([[0.0], np.cumsum(x * yv)])
    cyy = np.concatenate([[0.0], np.cumsum(yv * yv)])

    best_J = np.inf
    best = (np.nan, np.nan, np.nan)
    for i in range(n - 1):
        for j in range(i + 1, n):
            cnt = j - i + 1
            if cnt < min_points:
                continue
            span = x[j] - x[i]
            if span < min_span_dec:
                continue
            Sx = cx[j + 1] - cx[i]
            Sy = cy[j + 1] - cy[i]
            Sxx = cxx[j + 1] - cxx[i]
            Sxy = cxy[j + 1] - cxy[i]
            Syy = cyy[j + 1] - cyy[i]
            denom = cnt * Sxx - Sx * Sx
            if denom <= 0:
                continue
            b = (cnt * Sxy - Sx * Sy) / denom          # slope
            a = (Sy - b * Sx) / cnt                     # intercept
            sse = Syy - a * Sy - b * Sxy                # residual sum of squares
            rmse = np.sqrt(max(sse, 0.0) / cnt)
            J = rmse / span ** span_power
            if J < best_J:
                best_J = J
                best = (float(b), float(fs[i]), float(fs[j]))
    return best


def fit_fractional_tf(u, y, samp_rate, n_hops=20, seed=0, coh_min=0.2,
                      m=1.0, fit_omega_L=True, f_H=None, f_fit_max=None,
                      nperseg=None, alpha_fixed=None, alpha_method='powerlaw',
                      alpha_min_span_dec=0.5, alpha_span_power=1.0):
    """Fit the 4-parameter fractional model {G, tau, alpha, omega_L} to (u, y).

    Frequency-domain fit of ``H_alpha(i*w)`` to the empirical transfer function,
    following guide_one_function.md: omega_0 is fixed to the geometric centre of
    the fitted band, omega_H and m are fixed, and the objective is the
    coherence-weighted complex-log error (fitting magnitude and phase together)::

        min sum_w  coh(w) * |log H_hat(w) - log H_model(w)|^2 .

    ``tau``/``alpha`` are seeded from the phase slope and log-magnitude slope,
    and ``G`` from the mean magnitude ratio. The nonlinear parameters are then
    refined with basin hopping (Nelder-Mead local search), mirroring the style
    of the previous damped-sine fit. When ``fit_omega_L`` is False the 3-param
    form {G, tau, alpha} is fit with omega_L fixed near ``1/T`` (useful for
    short segments; guide "Simplified version").

    Alpha estimation (``alpha_method``):
      ``'powerlaw'`` (default) -- alpha is estimated FIRST, directly from the
        empirical ``log10|H|`` vs ``log10 f`` data: the widest window that is also
        closest to a straight line (min ``J = RMSE / decade-span**alpha_span_power``,
        subject to ``alpha_min_span_dec``) is found by ``estimate_alpha_powerlaw``,
        alpha is set to its slope, and then held FIXED while {G, tau, omega_L} are
        fit. ``alpha_span_power`` > 1 relaxes the linearity requirement (favours
        wider windows). Falls back to the overall coherence-weighted slope if no
        window meets the span/point requirements.
      ``'joint'`` -- the original behaviour: alpha is a free parameter refined
        jointly with {tau, omega_L} by basin hopping.

    When ``alpha_fixed`` is not None, the fractional exponent is held at that
    value and only {G, tau, omega_L} are fit (this overrides ``alpha_method``).
    This supports the alternative three-model procedure that fits alpha in
    {-1 (integral), 0 (pass-through), +1 (derivative)}.

    Returns
    -------
    dict with keys ``G``, ``tau``, ``alpha``, ``omega_L``, ``omega_0``,
    ``omega_H``, ``m``, ``freq_r2`` (coherence-weighted log-domain R^2 over the
    band), ``n_band`` (number of frequencies used) and, for the power-law method,
    ``alpha_f_lo`` / ``alpha_f_hi`` (the chosen power-law window). If the slope
    ``alpha`` can be estimated but the full {G, tau, omega_L} fit cannot (too few
    reliable frequencies, or the optimiser failed), ``alpha`` is returned with the
    remaining parameters NaN. All-NaN only when even the slope cannot be estimated
    (fewer than 3 reliable frequencies).
    """
    nan_out = {"G": np.nan, "tau": np.nan, "alpha": np.nan, "omega_L": np.nan,
               "omega_0": np.nan, "omega_H": np.nan, "m": m,
               "freq_r2": np.nan, "f_lo": np.nan, "f_hi": np.nan, "n_band": 0,
               "alpha_f_lo": np.nan, "alpha_f_hi": np.nan}

    f, omega, H_emp, coh, band = empirical_transfer_function(
        u, y, samp_rate, nperseg=nperseg, coh_min=coh_min)

    # Restrict the fitted band to where the power-law relationship is reliable
    # (guide steps 3/5). Above this the empirical transfer function stops
    # following a power law (noise, or discretisation near Nyquist), which would
    # bias alpha. Default: movement-relevant band, capped below Nyquist.
    if f_fit_max is None:
        f_fit_max = min(10.0, 0.45 * samp_rate / 2.0)
    band = band & (f <= f_fit_max)
    nband = int(np.count_nonzero(band))
    # Need at least a few reliable frequencies even to estimate the slope alpha.
    if nband < 3:
        return nan_out

    wf = omega[band]
    Hf = H_emp[band]
    cf = coh[band]
    logH = np.log(Hf)                      # complex log: magnitude + phase
    sum_c = float(np.sum(cf))
    w_min, w_max = float(wf.min()), float(wf.max())

    # Fixed structural parameters (guide steps 5-7).
    omega_0 = float(np.sqrt(w_min * w_max))
    # omega_H is the high-frequency roll-off. Keep it at/above the top of the
    # fitted band (default ~Nyquist) so the (1 + i*w/w_H)^(-m) term stays ~1
    # inside the band and does not steal slope from alpha; the band cap already
    # removes the unreliable high frequencies.
    if f_H is None:
        f_H = samp_rate / 2.0
    omega_H = float(2.0 * np.pi * f_H)

    T = len(np.asarray(u).ravel()) / float(samp_rate)
    tau_max = T

    def model_unit_gain(tau, alpha, wL):
        """Model with G = 1, i.e. exp of everything except the gain term."""
        s = 1j * wf
        return (np.exp(-s * tau) * ((s + wL) / omega_0) ** alpha
                * (1.0 + s / omega_H) ** (-m))

    def solve_gain(M):
        """Closed-form gain, split into magnitude and sign so phase wrapping
        near +-pi (sign-flipped signals) does not cancel out.

        log|G| is the coherence-weighted mean of log|H_hat| - log|M| (real, no
        wrapping). The sign is whichever of {+1, -1} gives the smaller
        coherence-weighted, properly wrapped phase residual angle(H_hat/(s*M)).
        Returns (G, mag_res, phase_res) with the residuals evaluated at the
        chosen sign.
        """
        log_absM = np.log(np.abs(M))
        log_absG = float(np.sum(cf * (logmag - log_absM)) / sum_c)
        mag_res = logmag - log_absM - log_absG
        d_pos = np.angle(Hf / M)              # residual phase if G > 0
        d_neg = np.angle(-Hf / M)             # residual phase if G < 0
        e_pos = float(np.sum(cf * d_pos ** 2))
        e_neg = float(np.sum(cf * d_neg ** 2))
        if e_neg < e_pos:
            return -np.exp(log_absG), mag_res, d_neg
        return np.exp(log_absG), mag_res, d_pos

    # --- Initialisation (guide "Practical parameter estimation") -----------
    logw = np.log(wf)
    logmag = np.log(np.abs(Hf))
    W = np.sqrt(cf)
    A = np.vstack([logw, np.ones_like(logw)]).T
    alpha0 = float(np.clip(
        np.linalg.lstsq(A * W[:, None], logmag * W, rcond=None)[0][0],
        -1.5, 1.5))

    # Alpha handling. ``alpha_hold`` (when not None) is the value the exponent is
    # held fixed at while {G, tau, omega_L} are fit. It comes from an explicit
    # ``alpha_fixed`` (three-alpha mode) or, by default, from the up-front
    # power-law estimate on log10|H| vs log10 f (see estimate_alpha_powerlaw).
    alpha_f_lo = alpha_f_hi = np.nan
    alpha_pl = np.nan
    if alpha_fixed is None and alpha_method == 'powerlaw':
        alpha_pl, alpha_f_lo, alpha_f_hi = estimate_alpha_powerlaw(
            f[band], np.abs(H_emp[band]), min_span_dec=alpha_min_span_dec,
            span_power=alpha_span_power)
        if np.isfinite(alpha_pl):
            alpha_pl = float(np.clip(alpha_pl, -1.5, 1.5))
    alpha_hold = (float(alpha_fixed) if alpha_fixed is not None
                  else (alpha_pl if np.isfinite(alpha_pl) else None))
    if alpha_hold is not None:
        alpha0 = float(alpha_hold)

    # Enough reliable frequencies to estimate the slope alpha, but too few to fit
    # the full {G, tau, omega_L} model: still return the alpha we could fit (with
    # the rest NaN) rather than discarding everything. ``alpha0`` is the
    # coherence-weighted log-log slope (the seed the joint fit also uses), used
    # when no fixed/power-law alpha applies.
    if nband < 5:
        out = dict(nan_out)
        out["alpha"] = float(alpha_hold) if alpha_hold is not None else float(alpha0)
        out["n_band"] = nband
        out["alpha_f_lo"], out["alpha_f_hi"] = float(alpha_f_lo), float(alpha_f_hi)
        return out

    phase = np.unwrap(np.angle(Hf))
    Aph = np.vstack([wf, np.ones_like(wf)]).T
    slope_ph = np.linalg.lstsq(Aph * W[:, None], phase * W, rcond=None)[0][0]
    tau0 = float(np.clip(-slope_ph, 0.0, tau_max))

    # omega_L is a LOW-frequency cutoff (guide step 4): it must sit at or below
    # the lowest analysed frequency, otherwise (i*w + w_L)^alpha flattens across
    # the band and alpha becomes unidentifiable. Bound it to [w_min/100, w_min].
    wL_lo, wL_hi = w_min / 100.0, w_min
    wL_fixed = float(np.clip(2.0 * np.pi / max(T, 1e-3), wL_lo, wL_hi))
    wL0 = wL_hi if fit_omega_L else wL_fixed

    def unpack(p):
        tau = float(np.clip(p[0], 0.0, tau_max))
        if alpha_hold is None:
            alpha = float(np.clip(p[1], -1.5, 1.5))
        else:
            alpha = float(alpha_hold)      # held fixed; p[1] is ignored
        if fit_omega_L:
            logwL = float(np.clip(p[2], np.log(wL_lo), np.log(wL_hi)))
            wL = float(np.exp(logwL))
        else:
            wL = wL_fixed
        return tau, alpha, wL

    def objective(p):
        tau, alpha, wL = unpack(p)
        M = model_unit_gain(tau, alpha, wL)
        if not np.all(np.isfinite(M)) or np.any(M == 0):
            return 1e12
        _, mag_res, phase_res = solve_gain(M)
        return float(np.sum(cf * (mag_res ** 2 + phase_res ** 2)))

    x0 = np.array([tau0, alpha0, np.log(max(wL0, 1e-6))])  # 3rd ignored if fixed

    try:
        result = basinhopping(
            objective, x0, niter=n_hops, seed=seed,
            minimizer_kwargs={"method": "Nelder-Mead"},
        )
        tau, alpha, wL = unpack(result.x)
    except Exception:
        # The exponent was estimated up front; keep it even though the
        # {G, tau, omega_L} optimisation failed.
        out = dict(nan_out)
        out["alpha"] = float(alpha_hold) if alpha_hold is not None else float(alpha0)
        out["n_band"] = nband
        out["alpha_f_lo"], out["alpha_f_hi"] = float(alpha_f_lo), float(alpha_f_hi)
        return out

    M = model_unit_gain(tau, alpha, wL)
    G, mag_res, phase_res = solve_gain(M)
    G = float(G)

    # Coherence-weighted log-domain R^2 over the band (magnitude + phase).
    ss_res = float(np.sum(cf * (mag_res ** 2 + phase_res ** 2)))
    logH_mean = np.sum(cf * logH) / sum_c
    ss_tot = float(np.sum(cf * np.abs(logH - logH_mean) ** 2))
    # Guard the near-constant case (e.g. a pure gain): with almost no variance
    # in log H the R^2 ratio is meaningless, so report it as undefined.
    freq_r2 = np.nan if ss_tot <= 1e-9 else 1.0 - ss_res / ss_tot

    return {"G": G, "tau": float(tau), "alpha": float(alpha),
            "omega_L": float(wL), "omega_0": omega_0, "omega_H": omega_H,
            "m": float(m), "freq_r2": float(freq_r2),
            "f_lo": float(f[band].min()), "f_hi": float(f[band].max()),
            "n_band": int(np.count_nonzero(band)),
            "alpha_f_lo": float(alpha_f_lo), "alpha_f_hi": float(alpha_f_hi)}


def reconstruct_irf_from_tf(params, u, samp_rate, n_lags,
                            detrend=False, smooth_lambda=0.0, irf_lpf=None):
    """Reconstruct the model IRF in the SAME basis as the empirical +-n_lags IRF,
    so the model curve overlays the measured IRF without any offset.

    A direct inverse transform of ``H_alpha(i*w)`` is NOT comparable to the
    empirical kernel. For integral-like fits (alpha < 0 with w_L << w_0) the
    transfer function has enormous gain at DC and very low frequency
    (``H(0) = G*(w_L/w_0)**alpha``); an ``irfft`` spreads that as a large
    constant plus a slow ramp across the window. The empirical IRF is a short,
    mean-removed, ridge-regularised kernel that cannot represent those
    long-timescale components, so a direct reconstruction floats above and
    ramps across the data (a vertical / low-frequency offset that is large for
    integral-like fits and negligible for pass-through fits).

    Instead we apply the (band-limited) model to the actual input to obtain the
    model-predicted output, then estimate the +-n_lags IRF from ``(u, y_model)``
    with the same ``TD_impulse_response`` estimator used for the data. The result
    is in the identical convention, window and regularisation as the empirical
    IRF -- offset-free by construction, and also immune to any lag-sign subtlety.
    Returns a kernel of length ``2*n_lags+1`` (all-NaN if the fit is invalid).
    """
    u = np.asarray(u, dtype=float).ravel()
    if not np.isfinite(params.get("alpha", np.nan)):
        return np.full(2 * n_lags + 1, np.nan)

    u0 = u - np.mean(u)
    n = len(u0)
    freqs = np.fft.rfftfreq(n, d=1.0 / samp_rate)
    omega = 2.0 * np.pi * freqs
    H = fractional_tf_model(
        omega, params["G"], params["tau"], params["alpha"],
        params["omega_L"], params["omega_0"], params["omega_H"],
        m=params.get("m", 1.0))

    # Apply the model only within its fitted band (DC/low-frequency gain of an
    # integral-like model is not supported by the finite kernel; see docstring).
    f_lo = params.get("f_lo", np.nan)
    f_hi = params.get("f_hi", np.nan)
    if np.isfinite(f_lo) and np.isfinite(f_hi):
        keep = (freqs >= f_lo) & (freqs <= f_hi)
    else:
        keep = freqs > 0
    H = np.where(np.isfinite(H) & keep, H, 0.0)

    y_model = np.fft.irfft(H * np.fft.rfft(u0), n=n)
    h, _ = TD_impulse_response(
        u0, y_model, n_lags, detrend=detrend, smooth_lambda=smooth_lambda,
        samp_rate=samp_rate, irf_lpf=irf_lpf)
    return h


def tf_time_domain_vaf(params, u, y, samp_rate, n_lags):
    """Time-domain validation (guide step 9): apply the fitted transfer function
    to the input and return the VAF of the predicted output against y, evaluated
    within the fitted band.

    The model is applied in the frequency domain (``y_hat = irfft(H*rfft(u))``)
    rather than by convolving a truncated kernel, so integral-like models with
    long-memory impulse responses are handled correctly. The prediction and the
    reference y are both band-limited to the fitted band ``[f_lo, f_hi]``: an
    integrator's gain explodes below the fitted band, and neither the fit nor
    the coherence supports frequencies above it, so scoring outside the band
    would be meaningless. ``n_lags`` is accepted for signature compatibility.
    """
    u = np.asarray(u, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if not np.isfinite(params.get("alpha", np.nan)):
        return np.nan
    u0 = u - np.mean(u)
    y0 = y - np.mean(y)
    n = len(u0)
    freqs = np.fft.rfftfreq(n, d=1.0 / samp_rate)
    omega = 2.0 * np.pi * freqs

    # Restrict to the fitted band (fall back to the full spectrum if unknown).
    f_lo = params.get("f_lo", np.nan)
    f_hi = params.get("f_hi", np.nan)
    if np.isfinite(f_lo) and np.isfinite(f_hi):
        keep = (freqs >= f_lo) & (freqs <= f_hi)
    else:
        keep = freqs > 0

    H = fractional_tf_model(
        omega, params["G"], params["tau"], params["alpha"],
        params["omega_L"], params["omega_0"], params["omega_H"],
        m=params.get("m", 1.0))
    H = np.where(np.isfinite(H) & keep, H, 0.0)

    U = np.fft.rfft(u0)
    Yb = np.fft.rfft(y0)
    Yb = np.where(keep, Yb, 0.0)             # band-limited reference
    y_band = np.fft.irfft(Yb, n=n)
    y_hat = np.fft.irfft(H * U, n=n)

    y_var = np.var(y_band)
    return np.nan if y_var == 0 else float(1.0 - np.var(y_band - y_hat) / y_var)


def classify_alpha(alpha):
    """Continuous integral/pass-through/derivative label from the fractional
    exponent alpha (heuristic thresholds from guide_one_function.md)."""
    if not np.isfinite(alpha):
        return "undetermined"
    if alpha < -0.5:
        return "integral-like"
    if alpha < 0.3:
        return "pass-through"
    if alpha < 0.8:
        return "partially-derivative"
    return "derivative-like"


# Fixed-alpha models for the optional three-model fitting mode
# (see plot_IRF_segments' ``three_alpha`` argument): (label, alpha, colour).
# alpha = -1 integral-like, 0 pass-through, +1 derivative-like.
THREE_ALPHA_MODELS = [
    ("integral",     -1.0, "tab:blue"),
    ("pass-through",  0.0, "tab:orange"),
    ("derivative",    1.0, "tab:red"),
]


def classify_fractional(u, y, samp_rate, n_lags=30, **fit_kwargs):
    """Convenience wrapper: fit the fractional model to (u, y) and attach the
    alpha-based classification and the time-domain validation VAF.

    Returns the ``fit_fractional_tf`` dict plus ``classification`` and
    ``td_vaf`` keys.
    """
    fit = fit_fractional_tf(u, y, samp_rate, **fit_kwargs)
    fit["classification"] = classify_alpha(fit["alpha"])
    fit["td_vaf"] = tf_time_domain_vaf(fit, u, y, samp_rate, n_lags)
    return fit


def _auto_n_lags(n_samples):
    """Chunk-sized two-sided half-width used when ``n_lags`` is ``None``.

    Mirrors ``basic_test``'s full-length choice (a causal kernel of ``N`` taps
    for ``N`` samples): a two-sided kernel has ``2*n_lags + 1`` taps, so
    ``n_lags = (N - 1) // 2`` makes the tap count match the chunk's sample count
    (an ~square, basic_test-like system). At least one lag is always returned.
    """
    return max(1, (int(n_samples) - 1) // 2)


def _center_trim(h, n_keep):
    """Trim a centered two-sided kernel (its last axis) to +-``n_keep`` lags.

    Works on a single kernel (1-D) or a stack of them (2-D, one per row). If the
    kernel is already +-n_keep (or shorter) it is returned unchanged.
    """
    h = np.asarray(h)
    center = (h.shape[-1] - 1) // 2
    if n_keep >= center:
        return h
    return h[..., center - n_keep:center + n_keep + 1]


def _predict_from_irf(irf, u, y, detrend):
    """Predict the output from a two-sided IRF.

    Implements ``y_hat[t] = sum_k h[k] u[t-k]`` -- a convolution of the input
    with the kernel, shifted by the kernel half-width ``(len(irf)-1)//2``. The
    offset is taken from the kernel itself, so this works for both the trimmed
    +-n_keep kernel and the full +-(n_keep+n_buffer) kernel returned with
    ``return_full=True``. The same baseline the IRF was estimated on is removed
    from the input first (a linear trend when ``detrend``, otherwise the mean),
    and the output's baseline (trend/mean) is added back so the prediction is in
    the original output units.
    """
    irf = np.asarray(irf, dtype=float)
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    half = (len(irf) - 1) // 2
    if detrend:
        u_c = signal.detrend(u, type='linear')
        baseline = y - signal.detrend(y, type='linear')   # the removed trend
    else:
        u_c = u - np.mean(u)
        baseline = np.mean(y)
    full = np.convolve(u_c, irf)
    y_hat = full[half:half + len(u_c)]
    return y_hat + baseline


def _segment_cv_vaf(in_sig, out_sig, starts, seg_len, irfs, detrend,
                    row_mask=None):
    """(Fix 1) Leave-one-segment-out cross-validated VAF.

    For each segment, the training IRF is the mean of the *other* segments'
    IRFs; that IRF predicts the held-out segment and its VAF is recorded. This
    estimates how well the IRF generalises across time, instead of the
    optimistic in-sample VAF.

    ``row_mask`` (full-signal boolean array, optional) restricts the scored
    samples of each held-out segment, matching IRFs that were fit with the same
    mask in ``TD_impulse_response`` (the x'>0 / x'<0 split).

    Returns
    -------
    vafs : ndarray
        Per-fold cross-validated VAF.
    recon : ndarray
        The concatenated held-out predictions in the original output units,
        aligned to ``out_sig`` (NaN where no segment covers a sample). This is
        exactly the signal whose per-fold VAF is reported above.
    """
    irfs = np.asarray(irfs)
    n_seg = len(starts)
    recon = np.full(len(out_sig), np.nan)
    if n_seg < 2:
        return np.asarray([]), recon

    vafs = []
    for i, start in enumerate(starts):
        train_irf = np.mean(np.delete(irfs, i, axis=0), axis=0)

        u_seg = np.asarray(in_sig[start:start + seg_len], dtype=float)
        y_seg = np.asarray(out_sig[start:start + seg_len], dtype=float)

        # Held-out prediction in original units; store it for the reconstruction.
        y_hat = _predict_from_irf(train_irf, u_seg, y_seg, detrend)
        recon[start:start + seg_len] = y_hat

        # Score in the centered/detrended space used for estimation. y_seg - y_hat
        # equals (centered y) - (centered prediction), so the VAF is identical to
        # scoring both centered signals.
        y_c = (signal.detrend(y_seg, type='linear') if detrend
               else y_seg - np.mean(y_seg))
        resid = y_seg - y_hat
        if row_mask is not None:
            # Score only the held-out samples inside the condition; np.var
            # removes the residual mean (the subset intercept of the fit).
            m = np.asarray(row_mask[start:start + seg_len], dtype=bool)
            if not np.any(m):
                continue
            y_c, resid = y_c[m], resid[m]
        y_var = np.var(y_c)
        if y_var > 0:
            vafs.append(1.0 - np.var(resid) / y_var)
    return np.asarray(vafs), recon


def derivative_sign_masks(sig, samp_rate, lp_hz=2.0, lp_order=2):
    """Boolean masks of the samples where a signal is increasing / decreasing.

    The derivative x' is taken with ``np.gradient`` after an optional
    zero-phase Butterworth low-pass (``lpf``, i.e. filtfilt, so the masks are
    not shifted in time). The smoothing matters: at 30 Hz the raw derivative of
    the joint angles changes sign every 2-3 samples, so without it the
    "x' > 0" periods are sample-level jitter rather than movement phases; at
    2 Hz they last ~0.35-0.6 s. ``lp_hz`` <= 0 or None uses the raw derivative.
    Samples with x' == 0 are in neither mask.

    Returns (pos_mask, neg_mask) for x' > 0 and x' < 0.
    """
    x = np.asarray(sig, dtype=float).ravel()
    if lp_hz is not None and lp_hz > 0:
        x = lpf(x - np.mean(x), lp_hz, samp_rate, lp_order)
    dx = np.gradient(x)
    return dx > 0, dx < 0


def reconstruct_output_from_irf(
    samp_rate, in_sig, out_sig, n_lags=30, n_buffer=None, seg_sec=120,
    overlap=0.0, cv=False, detrend=False, smooth_lambda=0.0, vaf_mode='kept',
    normalize=False, ridge_relative=False, irf_lpf=10.0, lpf_cutoff=None,
):
    """Reconstruct the output that the estimated IRF predicts.

    This is the exact prediction ``plot_IRF_segments`` scores as its VAF
    (``cv=False``: the full-signal IRF convolved with the input) or CV VAF
    (``cv=True``: leave-one-segment-out, each held-out segment predicted by the
    mean of the other segments' IRFs -- mirroring ``_segment_cv_vaf``). The
    estimation options must match the ``plot_IRF_segments`` call whose score you
    want to reproduce.

    The kernel used matches the one the VAF is scored on: the trimmed +-n_keep
    kernel under ``vaf_mode='kept'``, and the full kernel including the n_buffer
    lags under ``vaf_mode='full'`` (via ``TD_impulse_response(return_full=...)``),
    so the reconstruction reproduces the reported VAF in either mode.

    Note that ``plot_IRF_segments`` already returns these reconstructions in its
    ``fits`` dict (``fits['recon']`` and ``fits['recon_cv']``); prefer reusing
    those when you have run the analysis, and use this standalone helper only
    when you have not.

    The reconstruction is returned in the original output units (the per-segment
    mean, or linear trend when ``detrend``, is added back) so it can be overlaid
    directly on the measured output. For ``cv=True`` any samples not covered by a
    segment are left as NaN.
    """
    in_sig = np.asarray(in_sig, dtype=float).ravel()
    out_sig = np.asarray(out_sig, dtype=float).ravel()

    # Match plot_IRF_segments' optional causal LPF of both signals.
    if lpf_cutoff is not None and 0 < lpf_cutoff < samp_rate / 2.0:
        in_sig = causal_lpf(in_sig, lpf_cutoff, samp_rate)
        out_sig = causal_lpf(out_sig, lpf_cutoff, samp_rate)

    # n_lags=None -> size the kernel to the chunk (like basic_test / the toolbox
    # estimators): the whole signal for the full fit, the segment length for the
    # CV folds. No estimation buffer is used in that mode.
    auto_n_lags = n_lags is None
    if n_buffer is None:
        n_buffer = 0 if auto_n_lags else 0
    # In vaf_mode='full' reconstruct from the full estimated kernel (all lags),
    # matching how plot_IRF_segments scores the full/CV VAF.
    irf_kw = dict(
        n_buffer=n_buffer,
        detrend=detrend, smooth_lambda=smooth_lambda, vaf_mode=vaf_mode,
        normalize=normalize, ridge_relative=ridge_relative,
        samp_rate=samp_rate, irf_lpf=irf_lpf,
        return_full=(vaf_mode == 'full'))

    if not cv:
        nl = _auto_n_lags(len(in_sig)) if auto_n_lags else n_lags
        full_irf, _ = TD_impulse_response(in_sig, out_sig, nl, **irf_kw)
        return _predict_from_irf(full_irf, in_sig, out_sig, detrend)

    # Leave-one-segment-out reconstruction, matching _segment_cv_vaf.
    seg_len = int(round(seg_sec * samp_rate))
    step = int(round(seg_len * (1 - overlap)))
    if step < 1:
        raise ValueError("overlap too large; step becomes zero")
    starts = np.arange(0, len(in_sig) - seg_len + 1, step)

    nl = _auto_n_lags(seg_len) if auto_n_lags else n_lags

    irfs = []
    for start in starts:
        stop = start + seg_len
        irf, _ = TD_impulse_response(
            in_sig[start:stop], out_sig[start:stop], nl, **irf_kw)
        irfs.append(irf)
    irfs = np.asarray(irfs)

    recon = np.full(len(out_sig), np.nan)
    if len(starts) >= 2:
        for i, start in enumerate(starts):
            stop = start + seg_len
            train_irf = np.mean(np.delete(irfs, i, axis=0), axis=0)
            recon[start:stop] = _predict_from_irf(
                train_irf, in_sig[start:stop], out_sig[start:stop], detrend)
    return recon


def _fit_segment_fractional(segments, samp_rate, n_hops, n_lags, coh_min=0.2,
                            span_power=1.0):
    """Fit the fractional model to a list of (u, y) segment pairs; return arrays
    of alpha, G, tau, omega_L and the frequency-domain fit R^2.

    ``coh_min`` gates which frequencies enter the fit. For the time-shuffled
    null it is set to 0 so a (spurious) fit is still produced on the incoherent
    data, giving a null alpha distribution to compare against; otherwise the
    coherence gate would drop every shuffled segment to NaN. ``span_power`` is
    forwarded to the power-law alpha estimator (relaxes the linearity criterion).
    """
    alphas, Gs, taus, wLs, r2a = [], [], [], [], []
    for u_seg, y_seg in segments:
        f = fit_fractional_tf(u_seg, y_seg, samp_rate, n_hops=n_hops, seed=0,
                              coh_min=coh_min, alpha_span_power=span_power)
        alphas.append(f["alpha"])
        Gs.append(f["G"])
        taus.append(f["tau"])
        wLs.append(f["omega_L"])
        r2a.append(f["freq_r2"])
    return (np.asarray(alphas), np.asarray(Gs), np.asarray(taus),
            np.asarray(wLs), np.asarray(r2a))


def _fit_segment_fixed_alpha(segments, samp_rate, n_hops, n_lags, alpha_fixed,
                             coh_min=0.2):
    """Fit the fractional model with ``alpha`` FIXED to each (u, y) segment.

    Used by the three-model mode: with alpha pinned only {G, tau, omega_L} are
    fit. Returns a dict of per-segment
    arrays for the fitted values (``G``, ``tau``, ``omega_L``) and the two
    fit-quality measures (``freq_r2`` frequency-domain R^2 and ``td_vaf``
    time-domain variance accounted for).
    """
    Gs, taus, wLs, r2a, vafs = [], [], [], [], []
    for u_seg, y_seg in segments:
        f = fit_fractional_tf(u_seg, y_seg, samp_rate, n_hops=n_hops, seed=0,
                              coh_min=coh_min, alpha_fixed=alpha_fixed)
        Gs.append(f["G"])
        taus.append(f["tau"])
        wLs.append(f["omega_L"])
        r2a.append(f["freq_r2"])
        vafs.append(tf_time_domain_vaf(f, u_seg, y_seg, samp_rate, n_lags))
    return {"G": np.asarray(Gs), "tau": np.asarray(taus),
            "omega_L": np.asarray(wLs), "freq_r2": np.asarray(r2a),
            "td_vaf": np.asarray(vafs)}


def _swarm(ax, values, color, x_center=0.0, width=0.3, seed=0, med_frac=1.0):
    """Jittered strip/swarm scatter with a median line and an IQR band.

    The IQR band is limited to this group's x-range, so several groups can
    share one axis (e.g. actual vs. time-shuffled control). ``med_frac`` scales
    the horizontal length of the median line relative to ``width`` (1.0 spans
    the full group width; 0.5 makes it half as long).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    rng = np.random.default_rng(seed)
    jitter = (rng.random(values.size) - 0.5) * width
    ax.scatter(np.full(values.size, x_center) + jitter, values,
               s=25, color=color, alpha=0.75, edgecolor='none', zorder=3)
    med = float(np.median(values))
    q1, q3 = np.percentile(values, [25, 75])
    med_hw = width * med_frac
    ax.fill_betweenx([q1, q3], x_center - med_hw, x_center + med_hw,
                     color=color, alpha=0.15, zorder=1)      # IQR band
    ax.hlines(med, x_center - med_hw, x_center + med_hw,
              color='k', linewidth=1, zorder=4)              # median


def _normalized_energy_error(h, h_bar):
    """Normalized energy error D_E = sqrt( sum((h-h_bar)^2) / sum(h^2) ).

    ``h`` is a chunk IRF and ``h_bar`` the reference (mean) IRF. Returns NaN if
    the chunk IRF has zero energy (D_E undefined).
    """
    h = np.asarray(h, dtype=float).ravel()
    h_bar = np.asarray(h_bar, dtype=float).ravel()
    e_k = float(np.sum(h ** 2))
    if e_k <= 0:
        return np.nan
    e_err = float(np.sum((h - h_bar) ** 2))
    return float(np.sqrt(e_err / e_k))


def _irf_energy_errors(seg_pairs, irfs, mean_irf, n_lags, samp_rate,
                       detrend, smooth_lambda, vaf_mode, normalize,
                       ridge_relative, irf_lpf, n_shuffle=10, seed=0,
                       n_buffer=0):
    """Per-chunk normalized energy error of the raw estimated IRFs.

    Returns ``(real_de, shuf_de, pooled_real, pooled_shuf)``. ``real_de`` and
    ``shuf_de`` are each shape ``(n_chunks,)``; ``pooled_real`` and
    ``pooled_shuf`` are scalars.

    * ``real_de[k]`` -- energy error of chunk ``k``'s IRF (``irfs[k]``) against
      the mean IRF ``mean_irf`` (the reference ``h_bar``).
    * ``shuf_de[k]`` -- the same energy error, but for IRFs estimated after the
      chunk's *output* signal is randomly permuted in time. The permutation is
      repeated ``n_shuffle`` times per chunk (each re-estimating the IRF with
      the same ``TD_impulse_response`` settings as the real per-chunk loop) and
      the ``n_shuffle`` energy errors are averaged into one value per chunk --
      a time-shuffled null to compare the real distribution against.
    * ``pooled_real`` -- energy error pooled across chunks,
      ``sqrt( sum_k ||h_k - mean||^2 / sum_k ||h_k||^2 )``.
    * ``pooled_shuf`` -- the same pooled measure over every shuffled IRF (all
      chunks x shuffles), the pooled time-shuffled null.
    """
    mean_irf = np.asarray(mean_irf, dtype=float).ravel()

    real_de = np.array(
        [_normalized_energy_error(h, mean_irf) for h in irfs], dtype=float)

    irfs_arr = np.asarray(irfs, dtype=float)
    den_r = float(np.sum(irfs_arr ** 2))
    pooled_real = (float(np.sqrt(np.sum((irfs_arr - mean_irf) ** 2) / den_r))
                   if den_r > 0 else np.nan)

    shuf_de = np.full(len(seg_pairs), np.nan, dtype=float)
    num_s = 0.0    # pooled shuffled numerator   sum ||h_shuf - mean||^2
    den_s = 0.0    # pooled shuffled denominator  sum ||h_shuf||^2
    for k, (in_seg, out_seg) in enumerate(seg_pairs):
        out_seg = np.asarray(out_seg, dtype=float).ravel()
        vals = []
        for j in range(n_shuffle):
            rng = np.random.default_rng(seed + k * n_shuffle + j)
            out_shuf = rng.permutation(out_seg)
            irf_shuf, _ = TD_impulse_response(
                in_seg, out_shuf, n_lags, n_buffer=n_buffer,
                detrend=detrend, smooth_lambda=smooth_lambda, vaf_mode=vaf_mode,
                normalize=normalize, ridge_relative=ridge_relative,
                samp_rate=samp_rate, irf_lpf=irf_lpf)
            vals.append(_normalized_energy_error(irf_shuf, mean_irf))
            irf_shuf = np.asarray(irf_shuf, dtype=float).ravel()
            num_s += float(np.sum((irf_shuf - mean_irf) ** 2))
            den_s += float(np.sum(irf_shuf ** 2))
        vals = np.asarray(vals, dtype=float)
        if np.any(np.isfinite(vals)):
            shuf_de[k] = float(np.nanmean(vals))

    pooled_shuf = float(np.sqrt(num_s / den_s)) if den_s > 0 else np.nan

    return real_de, shuf_de, pooled_real, pooled_shuf


def _record_pooled_de(r):
    """Pooled normalized energy error D_E across one analysis's chunk IRFs.

    ``D_E = sqrt( sum_k ||h_k - mean||^2 / sum_k ||h_k||^2 )`` over the record's
    per-chunk IRFs ``irfs`` and their ``mean_irf``; NaN if the IRFs are missing
    or have zero energy. This is the real-data pooled D_E drawn as a swarm in
    ``plot_metrics_summary`` (panel 2) and as a histogram in
    ``plot_de_histogram_summary``.
    """
    irfs = np.asarray(r.get("irfs"), dtype=float)
    mean_irf = np.asarray(r.get("mean_irf"), dtype=float).ravel()
    if irfs.ndim != 2 or irfs.size == 0 or mean_irf.size == 0:
        return np.nan
    den = float(np.sum(irfs ** 2))
    if den <= 0:
        return np.nan
    num = float(np.sum((irfs - mean_irf) ** 2))
    return float(np.sqrt(num / den))


def classify_two_sided_irf(
    irf,
    samp_rate,
    local_width=None,
    broad_width=None,
    plot=False,         # plotting off by default; stats are shown on the segments figure
    title=None,         # Maybe make file_name
    irf_name=None,
    save_pdf=True,
    save_dir=None
):
    irf = np.asarray(irf).ravel().astype(float)
    n = len(irf)

    if n < 7:
        raise ValueError("IRF is too short")
    if samp_rate <= 0:
        raise ValueError("samp_rate must be positive")

    zero_idx = n // 2
    x_samp = np.arange(-zero_idx, n - zero_idx)
    x_sec = x_samp / samp_rate

    h = irf - np.mean(irf)
    total_energy = np.sum(h ** 2)
    if total_energy <= 0:
        raise ValueError("IRF has zero energy after mean removal")

    if local_width is None:
        local_width = max(2, n // 12)
    if broad_width is None:
        broad_width = max(local_width + 1, n // 4)

    peak_idx = np.argmax(np.abs(h))
    peak_lag_samples = int(x_samp[peak_idx])
    peak_lag_sec = float(x_sec[peak_idx])

    peak_mask = np.abs(x_samp - peak_lag_samples) <= local_width
    center_mask = np.abs(x_samp) <= local_width
    broad_center_mask = np.abs(x_samp) <= broad_width

    peak_localization = float(np.sum(h[peak_mask] ** 2) / total_energy)
    center_localization = float(np.sum(h[center_mask] ** 2) / total_energy)
    broad_fraction = float(np.sum(h[~peak_mask] ** 2) / total_energy)
    center_fraction = float(np.sum(h[broad_center_mask] ** 2) / total_energy)

    total_rms = np.sqrt(np.mean(h ** 2))
    delay_score = float(abs(peak_lag_samples) / (np.max(np.abs(x_samp)) + 1e-12))
    peakiness = float(np.max(np.abs(h)) / (total_rms + 1e-12))

    pre_mask = x_samp < (peak_lag_samples - local_width)
    post_mask = x_samp > (peak_lag_samples + local_width)

    pre_peak_mean = np.mean(h[pre_mask]) if np.any(pre_mask) else 0.0
    post_peak_mean = np.mean(h[post_mask]) if np.any(post_mask) else 0.0

    peak_to_peak = np.max(h) - np.min(h)
    irf_asymmetry = float(
        (post_peak_mean - pre_peak_mean) / (peak_to_peak + 1e-12)
    )

    discriminator_score = (
        3.83 +
        22.2 * peak_localization -
        68.5 * irf_asymmetry
    )

    if discriminator_score > 0:
        classification = "impulse-like"
    else:
        classification = "step-like"

    results = {
        "classification": classification,
        "peak_lag_samples": peak_lag_samples,
        "peak_lag_sec": peak_lag_sec,
        "peak_localization": peak_localization,
        "center_localization": center_localization,
        "broad_fraction": broad_fraction,
        "center_fraction": center_fraction,
        "irf_asymmetry": irf_asymmetry,
        "pre_peak_mean": pre_peak_mean,
        "post_peak_mean": post_peak_mean,
        "delay_score": delay_score,
        "peakiness": peakiness,
        "x_samples": x_samp,
        "x_sec": x_sec,
        "irf": irf,
        "peak_mask": peak_mask,
        "center_mask": center_mask,
    }

    if plot:
        fig, ax = plt.subplots(figsize=(8, 4.5))

        peak_left_sec = (peak_lag_samples - local_width) / samp_rate
        peak_right_sec = (peak_lag_samples + local_width) / samp_rate

        label_txt = f"IRF: {irf_name}" if irf_name is not None else "IRF"
        ax.plot(x_sec, irf, color='k', linewidth=2, label=label_txt)
        ax.axvline(0, color='0.7', linestyle='--', linewidth=1)
        ax.axhline(0, color='0.7', linewidth=1)
        ax.axvspan(
            peak_left_sec, peak_right_sec,
            color='tab:orange', alpha=0.15, label='Peak window'
        )

        ax.legend()
        ax.set_xlabel("Lag (s)")
        ax.set_ylabel("IRF")
        ax.set_title(
            (title + "\n" if title else "") +
            f"{classification} | peak lag={peak_lag_sec:.3f} s, "
            f"peak_localization={peak_localization:.3f}, "
            f"IRF asymmetry={irf_asymmetry:.3f}"
        )

        plt.tight_layout()

        if save_pdf:
            stem = Path(title).stem
            pdf_name = f"{stem}_{title}_{irf_name}_IRF_class.pdf"

            if save_dir is None:
                pdf_path = Path(pdf_name)
            else:
                pdf_path = Path(save_dir) / pdf_name

            _save_fig(fig, pdf_path, save_pdf=save_pdf)

        # if save_pdf:
        #     stem = (title if title else (irf_name if irf_name else "classify_two_sided_irf"))
        #     stem = str(stem)[:16].replace(" ", "_").replace("/", "-")
        #     pdf_name = f"{stem}_IRF_classification.pdf"
        #     pdf_path = Path(pdf_name) if save_dir is None else Path(save_dir) / pdf_name
        #     fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
        #     print(f"Saved PDF: {pdf_path}")

        plt.show()

    return results


def _irf_freq_response(h, lag_samples, samp_rate, freqs):
    """Frequency response of a two-sided IRF kernel (DTFT evaluated at ``freqs``).

    ``H(f) = sum_k h[k] * exp(-i 2 pi f * lag_samples[k] / samp_rate)``. Using the
    signed lag samples makes this directly comparable to the fitted transfer
    function ``fractional_tf_model`` (a positive delay gives a ``-w*tau`` phase).
    """
    h = np.asarray(h, dtype=float)
    E = np.exp(-1j * 2.0 * np.pi * np.outer(freqs, lag_samples) / samp_rate)
    return E @ h


def plot_IRF_segments(
    samp_rate,
    in_sig,
    out_sig,
    in_name,
    out_name,
    file_name,
    n_lags=30,
    n_buffer=None,
    seg_sec=120,
    overlap=0.0,
    save_pdf=True,
    save_png=None,
    save_dir=None,
    fit_model=True,
    n_hops=20,
    detrend=False,
    smooth_lambda=0.0,
    vaf_mode='full',
    cv_vaf=False,
    lpf_cutoff=None,
    irf_lpf=10.0,
    three_alpha=False,
    signif_vaf=0.05,
    normalize=False,
    ridge_relative=False,
    alpha_span_power=1.0,
    split_deriv=False,
    split_on='position',
    split_lp_hz=2.0,
    split_pos=None,
    split_pos_name=None
):
    """
    Split signals into segments, compute a TD impulse response for each segment,
    plot each IRF as a thin line, plot the mean IRF as a thick line, and compute
    VAF from the full-length IRF.

    The alpha-based classification (integral/pass-through/derivative) and a few
    geometric IRF descriptors are annotated on the plot.

    When ``fit_model`` is True, the fractional-order transfer function
    ``H_alpha(s) = G e^{-s tau} ((s+w_L)/w_0)^alpha (1 + s/w_H)^{-m}`` is fit to
    every segment (frequency-domain, coherence-weighted) via basin hopping. The
    reconstructed IRF ``h_alpha(t)`` of the full-signal fit is overlaid as a
    dashed green curve (the time-domain validation), a narrow column of swarm
    plots (alpha, G, tau, omega_L, frequency-domain R^2) marks the median and IQR
    of the per-segment fits, and a Bode column on the far right shows the
    frequency response (magnitude and phase) of the raw IRFs and of the fitted
    model, using the same line styles as the time-domain panel (thin steelblue
    segments, thick black mean, dashed green fit).

    Optional VAF-quality improvements (all off by default, preserving the
    original behaviour):
      ``detrend``       -- linearly detrend each segment / the full signal
                           before IRF estimation (Fix 4).
      ``smooth_lambda`` -- second-difference smoothness prior in the estimator,
                           replacing the post-hoc taper (Fix 3).
      ``vaf_mode``      -- 'kept' scores only the trimmed IRF actually returned
                           rather than the full estimated kernel (Fix 2).
      ``cv_vaf``        -- also compute a leave-one-segment-out cross-validated
                           VAF and show its median on the plot (Fix 1).
      ``lpf_cutoff``    -- causal Butterworth low-pass cutoff in Hz applied to
                           both the input and output signals before any IRF
                           estimation (default None, not 10.0 Hz; set None/<=0 to skip).
      ``irf_lpf``       -- zero-phase Butterworth low-pass cutoff in Hz (order 4)
                           applied to each estimated IRF *kernel* (not the
                           signals), suppressing high-frequency estimation noise
                           in the kernel; forwarded to every TD_impulse_response
                           call and to the model-IRF reconstruction so the
                           overlay is filtered identically. Default 10.0 Hz
                           (matches the EMG low-pass); set None/<=0 to skip.
      ``normalize``     -- (Fix 5) z-score input and output before IRF estimation
                           (kernel rescaled back to physical units), fixing
                           gain-driven conditioning issues.
      ``ridge_relative``-- (Fix 6) scale the ridge to input power so
                           regularization is gain-independent.
    ``detrend``, ``smooth_lambda``, ``vaf_mode``, ``normalize`` and
    ``ridge_relative`` are forwarded to every ``TD_impulse_response`` call.

    Alternative three-model fitting (``three_alpha``, off by default):
      Instead of fitting one free-alpha fractional model, fit three models with
      alpha fixed at -1 (integral), 0 (pass-through) and +1 (derivative), each in
      its own colour (see ``THREE_ALPHA_MODELS``). The narrow middle column then
      reports all three models' fitted values (G, tau, omega_L) and fit quality
      (freq R^2 and time-domain VAF) as three side-by-side swarms per panel, and
      the IRF panel and Bode column overlay the three model curves -- but only
      for models whose time-domain VAF exceeds ``signif_vaf`` (i.e. that are
      "significant"). The free-alpha ``mean_fit`` is still computed and returned
      so the text summary written by the callers is unaffected.

    Derivative-sign split (``split_deriv``, off by default): the IRFs are also
    computed separately on the x' > 0 and x' < 0 periods. With
    ``split_on='position'`` (default) x is the joint position ``split_pos``
    (named ``split_pos_name``), which the caller must pass, so the periods come
    from the position derivative whether the output is position or velocity;
    ``split_on='input'`` / ``'output'`` use in_sig / out_sig instead. x' is the
    derivative after a ``split_lp_hz`` zero-phase low-pass (see
    ``derivative_sign_masks``). Each conditional IRF is the same estimator with
    only the output samples inside that period fitted
    (``TD_impulse_response(row_mask=...)``), per segment and on the full
    signal, with the same options as the all-samples IRF. The two are drawn in
    panels next to the all-samples IRF (sharing one y axis), each with the
    all-samples mean IRF as a dashed reference; results are returned in
    ``fits["split"]``. The fractional fit, D_E and Bode column remain those of
    the all-samples IRF.

    Optionally saves the figure as a PDF and/or a matching PNG. ``save_pdf`` and
    ``save_png`` are independent; ``save_png=None`` (default) follows ``save_pdf``
    so a PNG accompanies each saved PDF unless overridden.
    """
    # Make saved graph text selectable and editable in the PDF viewer rathert than drawn vector shapes
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    in_sig = np.asarray(in_sig, dtype=float).ravel()
    out_sig = np.asarray(out_sig, dtype=float).ravel()

    if len(in_sig) != len(out_sig):
        raise ValueError("in_sig and out_sig must have the same length")

    # Causal low-pass filter (default 10 Hz) on BOTH the input and output
    # signals before IRF estimation. A one-directional Butterworth (lfilter,
    # see causal_lpf) is used so no future samples leak into the present,
    # preserving causality. Filtering both signals identically removes
    # high-frequency noise while leaving the in-band transfer function they
    # share unchanged. Skipped if the cutoff is not below Nyquist.
    if lpf_cutoff is not None and lpf_cutoff > 0 and lpf_cutoff < samp_rate / 2.0:
        in_sig = causal_lpf(in_sig, lpf_cutoff, samp_rate)
        out_sig = causal_lpf(out_sig, lpf_cutoff, samp_rate)

    if not (0 <= overlap < 1):
        raise ValueError("overlap must satisfy 0 <= overlap < 1")

    seg_len = int(round(seg_sec * samp_rate))
    if seg_len <= 2:
        raise ValueError("Segment length is too short")

    # n_lags=None -> size the kernel to the chunk (segment) length, like
    # basic_test. The resolved n_lags is used for every per-chunk and full-signal
    # IRF so their kernels stay the same length. n_buffer=None picks the usual
    # default (0 extra lags when n_lags is auto-sized, else 0).
    auto_n_lags = n_lags is None
    if auto_n_lags:
        n_lags = _auto_n_lags(seg_len)
    if n_buffer is None:
        n_buffer = 0 if auto_n_lags else 0

    step = int(round(seg_len * (1 - overlap)))
    if step < 1:
        raise ValueError("overlap too large; step becomes zero")

    starts = np.arange(0, len(in_sig) - seg_len + 1, step)
    if len(starts) == 0:
        raise ValueError("Signal is shorter than one full segment")

    # In vaf_mode='full' the VAF is scored on the full estimated kernel (all
    # n_keep + n_buffer lags), so cross-validation, the output reconstruction and
    # the IRF-shape classification use that full kernel too (return_full=True).
    # The IRF itself is always *visualized* with only the trimmed +-n_lags kernel.
    use_full = (vaf_mode == 'full')

    irfs_est = []           # estimation kernels (full when use_full), for CV etc.
    seg_pairs = []          # (u, y) per segment, for the fractional fit
    for start in starts:
        stop = start + seg_len
        in_seg = in_sig[start:stop]
        out_seg = out_sig[start:stop]

        irf, _ = TD_impulse_response(
            in_seg, out_seg, n_lags, n_buffer=n_buffer,
            detrend=detrend, smooth_lambda=smooth_lambda, vaf_mode=vaf_mode,
            normalize=normalize, ridge_relative=ridge_relative,
            samp_rate=samp_rate, irf_lpf=irf_lpf, return_full=use_full)
        irfs_est.append(irf)
        seg_pairs.append((in_seg, out_seg))

    irfs_est = np.asarray(irfs_est)
    # Trimmed +-n_lags kernels for visualization (no-op unless use_full).
    irfs = _center_trim(irfs_est, n_lags)
    mean_irf = np.mean(irfs, axis=0)

    # Per-chunk normalized energy error of the raw estimated IRFs against the
    # mean IRF, and a time-shuffled-output null (10 shuffles/chunk, averaged).
    # Compared on the figure with a Mann-Whitney U test. Only used in the
    # fit-model layout, which has room for the extra panel. (Visualization
    # diagnostic -> uses the trimmed kernels.)
    real_de, shuf_de = (np.asarray([]), np.asarray([]))
    pooled_de_real, pooled_de_shuf = (np.nan, np.nan)
    if fit_model:
        real_de, shuf_de, pooled_de_real, pooled_de_shuf = _irf_energy_errors(
            seg_pairs, irfs, mean_irf, n_lags, samp_rate,
            detrend, smooth_lambda, vaf_mode, normalize, ridge_relative,
            irf_lpf, n_buffer=n_buffer)

    full_irf_est, full_vaf = TD_impulse_response(
        in_sig, out_sig, n_lags, n_buffer=n_buffer,
        detrend=detrend, smooth_lambda=smooth_lambda, vaf_mode=vaf_mode,
        normalize=normalize, ridge_relative=ridge_relative,
        samp_rate=samp_rate, irf_lpf=irf_lpf, return_full=use_full)
    full_irf = _center_trim(full_irf_est, n_lags)   # trimmed for visualization

    # (Fix 1) optional leave-one-segment-out cross-validated VAF over the full
    # estimation kernels (all lags in 'full' mode), plus the concatenated
    # held-out reconstruction it is scored on.
    cv_vafs = np.asarray([])
    recon_cv = None
    if cv_vaf:
        cv_vafs, recon_cv = _segment_cv_vaf(
            in_sig, out_sig, starts, seg_len, irfs_est, detrend)

    # Full-signal in-sample reconstruction from the estimation kernel, so it
    # matches full_vaf (scored on that same kernel, i.e. all lags in 'full').
    recon_full = _predict_from_irf(full_irf_est, in_sig, out_sig, detrend)

    lag_samples = np.arange(-n_lags, n_lags + 1)
    lag_sec = lag_samples / samp_rate

    # Geometric peak descriptors of the trimmed IRF, matching the plotted +-n_lags
    # kernel these are annotated on (visualization, not the fractional alpha fit).
    try:
        stats = classify_two_sided_irf(full_irf, samp_rate, plot=False)
    except Exception as exc:
        print(f"classify_two_sided_irf failed: {exc}")
        stats = None

    # Conditional IRFs on the x' > 0 and x' < 0 periods: same estimator, same
    # options and segments as above; only the fitted output samples are
    # restricted (TD_impulse_response(row_mask=...)).
    split = None
    if split_deriv:
        if split_on == 'position':
            if split_pos is None:
                raise ValueError("split_on='position' needs split_pos (the "
                                 "position signal defining the periods)")
            split_sig = np.asarray(split_pos, dtype=float).ravel()
            if len(split_sig) != len(in_sig):
                raise ValueError("split_pos must have the same length as "
                                 "in_sig")
            split_name = split_pos_name or "position"
        elif split_on == 'input':
            split_sig, split_name = in_sig, in_name
        elif split_on == 'output':
            split_sig, split_name = out_sig, out_name
        else:
            raise ValueError("split_on must be 'position', 'input' or "
                             "'output'")
        pos_mask, neg_mask = derivative_sign_masks(
            split_sig, samp_rate, lp_hz=split_lp_hz)
        split = {"split_on": split_on, "split_name": split_name,
                 "lp_hz": split_lp_hz, "n_segments": len(starts)}
        split_kw = dict(
            n_buffer=n_buffer, detrend=detrend, smooth_lambda=smooth_lambda,
            vaf_mode=vaf_mode, normalize=normalize,
            ridge_relative=ridge_relative, samp_rate=samp_rate,
            irf_lpf=irf_lpf, return_full=use_full)
        n_par = 2 * (n_lags + n_buffer) + 1     # estimated kernel taps

        # Alpha of the conditional IRFs, from the SAME per-chunk estimator as
        # the reported all-samples alpha (_fit_segment_fractional ->
        # fit_fractional_tf on the Welch spectra of a contiguous (u, y) chunk;
        # nothing about that estimator is changed). The x' > 0 / x' < 0 samples
        # are not contiguous, so each chunk's recorded output has the
        # all-samples IRF's prediction swapped for the conditional IRF's:
        #     y_c = y + (h_c * u) - (h_all * u)
        # The residual (noise, coherence) stays the recorded one, and with
        # h_c = h_all this is exactly the recorded chunk (the reported alpha).
        # Control: the same with each chunk's mask circularly shifted by half a
        # chunk -- same number and run structure of samples, but unrelated to
        # the movement direction -- showing how much alpha moves just from
        # fitting the IRF on a subset of the data.
        split_alpha = fit_model and not three_alpha
        yhat_all = ([_predict_from_irf(h, u_k, y_k, detrend)
                     for h, (u_k, y_k) in zip(irfs_est, seg_pairs)]
                    if split_alpha else None)

        def _cond_alphas(kernels):
            """Per-chunk alpha for conditional kernels (None = skipped chunk)."""
            out = np.full(len(kernels), np.nan)
            pairs, idx = [], []
            for k, h_c in enumerate(kernels):
                if h_c is None:
                    continue
                u_k, y_k = seg_pairs[k]
                y_c = (y_k + _predict_from_irf(h_c, u_k, y_k, detrend)
                       - yhat_all[k])
                pairs.append((u_k, y_c))
                idx.append(k)
            if pairs:
                a, *_ = _fit_segment_fractional(
                    pairs, samp_rate, n_hops, n_lags,
                    span_power=alpha_span_power)
                out[idx] = a
            return out

        def _finite_median(a):
            a = np.asarray(a, dtype=float)
            a = a[np.isfinite(a)]
            return float(np.median(a)) if a.size else np.nan

        for key, mask in (("pos", pos_mask), ("neg", neg_mask)):
            seg_est = []
            per_chunk, per_chunk_shift = [], []   # None = chunk skipped
            for start in starts:
                u_k = in_sig[start:start + seg_len]
                y_k = out_sig[start:start + seg_len]
                m = mask[start:start + seg_len]
                if np.count_nonzero(m) <= n_par:
                    # too few samples to estimate this segment
                    per_chunk.append(None)
                    per_chunk_shift.append(None)
                    continue
                h_s, _ = TD_impulse_response(u_k, y_k, n_lags, row_mask=m,
                                             **split_kw)
                seg_est.append(h_s)
                per_chunk.append(h_s)
                if split_alpha:
                    h_sh, _ = TD_impulse_response(
                        u_k, y_k, n_lags, row_mask=np.roll(m, seg_len // 2),
                        **split_kw)
                    per_chunk_shift.append(h_sh)
            seg_est = np.asarray(seg_est)
            if split_alpha:
                alphas_c = _cond_alphas(per_chunk)
                alphas_sh = _cond_alphas(per_chunk_shift)
            else:
                alphas_c = alphas_sh = np.asarray([])
            seg_irfs = (_center_trim(seg_est, n_lags) if len(seg_est)
                        else np.empty((0, 2 * n_lags + 1)))
            full_s_est, vaf_s = TD_impulse_response(
                in_sig, out_sig, n_lags, row_mask=mask, **split_kw)
            full_s = _center_trim(full_s_est, n_lags)
            cv_s = np.asarray([])
            if cv_vaf and len(seg_est) == len(starts):
                cv_s, _ = _segment_cv_vaf(in_sig, out_sig, starts, seg_len,
                                          seg_est, detrend, row_mask=mask)
            try:
                st_s = classify_two_sided_irf(full_s, samp_rate, plot=False)
            except Exception as exc:
                print(f"classify_two_sided_irf failed ({key}): {exc}")
                st_s = None
            split[key] = {
                "mask": mask,
                "frac": float(np.mean(mask)),
                "irfs": seg_irfs,
                "mean_irf": (np.mean(seg_irfs, axis=0) if len(seg_irfs)
                             else np.full(2 * n_lags + 1, np.nan)),
                "full_irf": full_s,
                "full_vaf": vaf_s,
                "cv_vaf": cv_s,
                "stats": st_s,
                "r_vs_all": float(np.corrcoef(full_s, full_irf)[0, 1]),
                # Per-chunk alphas (NaN = skipped / failed chunk) and their
                # finite median, as for the all-samples alpha; plus the
                # shifted-mask control.
                "alphas": alphas_c,
                "alpha_median": _finite_median(alphas_c),
                "alphas_shifted": alphas_sh,
                "alpha_shifted_median": _finite_median(alphas_sh),
            }

    # Fit the fractional-order transfer function per segment, and once to the
    # full-length signals for the overlaid model curve / reported alpha.
    fit_alpha = fit_G = fit_tau = fit_wL = fit_r2 = np.asarray([])
    fit_alpha_shuf = np.asarray([])   # per-chunk alpha null (time-shuffled output)
    # Per-chunk distance of alpha to the real chunk-median alpha ("actual" value),
    # for the real chunks and the shuffled null. Replaces freq R^2 as the alpha
    # quality/consistency metric.
    fit_alpha_dist = np.asarray([])
    fit_alpha_dist_shuf = np.asarray([])
    alpha_iqr = np.nan   # IQR of the per-chunk alphas (alpha consistency)
    alpha_q1 = alpha_q3 = np.nan   # the Q1/Q3 alpha quartiles behind that IQR
    alpha_median = np.nan          # representative alpha = median of per-chunk
    classification_median = "undetermined"
    mean_fit = None
    alpha_fits = []          # 3 full-signal fixed-alpha fits (three_alpha mode)
    alpha_seg_fits = []      # matching per-segment fits, one dict per model
    if fit_model:
        if three_alpha:
            # Full-signal free-alpha fit (kept so three_alpha callers reading
            # mean_fit are unaffected).
            mean_fit = classify_fractional(
                in_sig, out_sig, samp_rate, n_lags=n_lags, n_hops=n_hops,
                alpha_span_power=alpha_span_power)
            # Alternative procedure: three models with alpha fixed at -1/0/+1.
            for name, a_fixed, color in THREE_ALPHA_MODELS:
                fit = fit_fractional_tf(
                    in_sig, out_sig, samp_rate, n_hops=n_hops,
                    alpha_fixed=a_fixed)
                fit["classification"] = name
                fit["color"] = color
                fit["alpha_fixed"] = a_fixed
                fit["td_vaf"] = tf_time_domain_vaf(
                    fit, in_sig, out_sig, samp_rate, n_lags)
                fit["significant"] = bool(
                    np.isfinite(fit["td_vaf"]) and fit["td_vaf"] > signif_vaf)
                alpha_fits.append(fit)
                alpha_seg_fits.append(_fit_segment_fixed_alpha(
                    seg_pairs, samp_rate, n_hops, n_lags, a_fixed))
        else:
            # Original single free-alpha model: per-segment swarm of parameters.
            fit_alpha, fit_G, fit_tau, fit_wL, fit_r2 = _fit_segment_fractional(
                seg_pairs, samp_rate, n_hops, n_lags, span_power=alpha_span_power)
            # Per-chunk alpha null: refit the free-alpha model to each chunk after
            # time-shuffling its output (destroying the input-output relation),
            # with the coherence gate open (coh_min=0) so a spurious fit is still
            # produced. Its alpha distribution is compared to the real per-chunk
            # alphas by a Mann-Whitney U test on the alpha swarm panel.
            shuf_segments = [
                (u_seg, np.random.default_rng(1000 + k).permutation(
                    np.asarray(y_seg, dtype=float)))
                for k, (u_seg, y_seg) in enumerate(seg_pairs)
            ]
            fit_alpha_shuf, *_ = _fit_segment_fractional(
                shuf_segments, samp_rate, n_hops, n_lags, coh_min=0.0,
                span_power=alpha_span_power)
            # Distance of each chunk's alpha to the real chunk-median alpha (the
            # "actual" alpha value); the shuffled distances use the SAME real
            # median as reference. nanmedian ignores NaN chunk fits.
            med_alpha = (np.nanmedian(fit_alpha)
                         if np.size(fit_alpha) else np.nan)
            fit_alpha_dist = np.abs(fit_alpha - med_alpha)
            fit_alpha_dist_shuf = np.abs(fit_alpha_shuf - med_alpha)
            # Whole-signal free-alpha fit: alpha AND {G, tau, omega_L} are fit
            # (the restored default). Drives the model overlay and the reported
            # alpha/G/tau/omega_L. The power-law estimator inside the fit fills
            # alpha_f_lo/hi with the window alpha was estimated over, so the |H|
            # panels shade that window (and the slope-alpha reference line is drawn
            # there). Matches the per-chunk free-alpha fits above, so the swarm /
            # IQR / shuffled-null and the overlay use one consistent method.
            mean_fit = classify_fractional(
                in_sig, out_sig, samp_rate, n_lags=n_lags, n_hops=n_hops,
                alpha_span_power=alpha_span_power)

        # All alpha statistics (median, IQR, Q1/Q3, classification) reported and
        # plotted everywhere are computed from the FINITE per-chunk alphas only:
        # NaN fits (e.g. dropped low-coherence chunks) are ignored, never
        # propagated into the median / IQR / quartiles.
        _fa = np.asarray(fit_alpha, dtype=float).ravel()
        _fa = _fa[np.isfinite(_fa)]
        if _fa.size:
            alpha_median = float(np.median(_fa))
            alpha_q1, alpha_q3 = (float(v) for v in np.percentile(_fa, [25, 75]))
            alpha_iqr = float(alpha_q3 - alpha_q1)
        elif mean_fit is not None:
            # No finite per-chunk free-alpha fits (e.g. three_alpha mode): fall
            # back to the full-signal fit for the representative alpha (IQR / Q1 /
            # Q3 stay NaN, as there is no per-chunk spread to report).
            alpha_median = float(mean_fit.get("alpha", np.nan))
        if np.isfinite(alpha_median):
            classification_median = classify_alpha(alpha_median)
        elif mean_fit is not None:
            classification_median = mean_fit.get("classification", "undetermined")

    # Layout: wide IRF panel on the left, a narrow swarm-parameter column, and a
    # Bode column (magnitude over phase) on the far right. With the derivative
    # split, the x' > 0 and x' < 0 IRF panels sit right of the all-samples
    # panel; the two share one y axis, and the all-samples panel keeps its own
    # autoscaling (unchanged figure content).
    ax_pos = ax_neg = None
    if fit_model:
        if split is not None:
            fig = plt.figure(figsize=(21.5, 7.5), constrained_layout=True)
            gs = fig.add_gridspec(6, 5, width_ratios=[3.2, 2.6, 2.6, 1.0, 1.8],
                                  height_ratios=[1.1, 1, 1, 1, 1, 1])
            ax_pos = fig.add_subplot(gs[:, 1])
            ax_neg = fig.add_subplot(gs[:, 2], sharey=ax_pos)
            c_sw, c_bode = 3, 4
        else:
            fig = plt.figure(figsize=(13.5, 7.5), constrained_layout=True)
            gs = fig.add_gridspec(6, 3, width_ratios=[3.2, 1.0, 1.8],
                                  height_ratios=[1.1, 1, 1, 1, 1, 1])
            c_sw, c_bode = 1, 2
        ax = fig.add_subplot(gs[:, 0])
        ax_de = fig.add_subplot(gs[0, c_sw])   # energy-error swarms (over the top)
        ax_r2 = fig.add_subplot(gs[1, c_sw])
        ax_amp = fig.add_subplot(gs[2, c_sw])
        ax_tau = fig.add_subplot(gs[3, c_sw])
        ax_om = fig.add_subplot(gs[4, c_sw])
        ax_t0 = fig.add_subplot(gs[5, c_sw])
        ax_bmag = fig.add_subplot(gs[0:3, c_bode])
        ax_bphase = fig.add_subplot(gs[3:6, c_bode])
    elif split is not None:
        fig, (ax, ax_pos, ax_neg) = plt.subplots(
            1, 3, figsize=(18, 5),
            gridspec_kw={"width_ratios": [3.2, 2.6, 2.6]})
        ax_neg.sharey(ax_pos)
    else:
        fig, ax = plt.subplots(figsize=(8, 5))

    for irf in irfs:
        ax.plot(lag_sec, irf, color='steelblue', alpha=0.35, linewidth=1)

    vaf_term = "kept VAF" if vaf_mode == 'kept' else "full VAF"
    mean_label = f"Mean IRF ({vaf_term} = {full_vaf:.3g}"
    if cv_vaf and cv_vafs.size:
        mean_label += f"; CV VAF = {np.nanmedian(cv_vafs):.3g}"
    mean_label += ")"
    ax.plot(
        lag_sec,
        mean_irf,
        color='black',
        linewidth=3,
        label=mean_label
    )

    # Overlay the model IRF, reconstructed in the same +-n_lags basis as the
    # measured IRF (see reconstruct_irf_from_tf) so the two align without any
    # offset. Comparing this model IRF to the measured IRF is the time-domain
    # validation of the frequency-domain fit. The free-alpha legend reports the
    # alpha consistency metric (median per-chunk |alpha - median(alpha)|).
    if three_alpha:
        # Three fixed-alpha model IRFs, each in its own colour -- but only the
        # significant ones (time-domain VAF > signif_vaf) are drawn.
        for fit in alpha_fits:
            if not fit["significant"] or not np.isfinite(fit["alpha"]):
                continue
            model_curve = reconstruct_irf_from_tf(
                fit, in_sig, samp_rate, n_lags,
                detrend=detrend, smooth_lambda=smooth_lambda, irf_lpf=irf_lpf)
            ax.plot(
                lag_sec, model_curve, color=fit["color"], linewidth=2,
                linestyle='--',
                label=(rf"{fit['classification']} "
                       rf"($\alpha$={fit['alpha_fixed']:+.0f}, "
                       rf"VAF={fit['td_vaf']:.2f})")
            )
    elif mean_fit is not None and np.isfinite(mean_fit["alpha"]):
        model_curve = reconstruct_irf_from_tf(
            mean_fit, in_sig, samp_rate, n_lags,
            detrend=detrend, smooth_lambda=smooth_lambda, irf_lpf=irf_lpf)
        ax.plot(
            lag_sec, model_curve, color='green', linewidth=2, linestyle='--',
            label=(rf"Fractional fit (median $\alpha$={alpha_median:+.2f}, "
                   rf"IQR $\alpha$={alpha_iqr:.3g})"
                   if np.isfinite(alpha_iqr) else
                   rf"Fractional fit (median $\alpha$={alpha_median:+.2f})")
        )

    ax.axhline(0, color='0.7', linewidth=1)
    ax.axvline(0, color='0.7', linewidth=1, linestyle='--')
    ax.set_xlim(lag_sec[0], lag_sec[-1])
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("IRF")
    ax.set_title(
        f"{file_name}: {in_name} -> {out_name}\n"
        + ("All samples, " if split is not None else "")
        + f"{seg_sec:.0f}s segments, overlap={overlap:.0%}, n={len(irfs)}"
    )

    # Annotate the alpha-based classification (from the full-signal fractional
    # fit) plus a few geometric IRF descriptors for context.
    lines = []
    if three_alpha:
        lines.append(r"3-model fit ($\alpha$ fixed -1/0/+1):")
        for fit in alpha_fits:
            mark = "*" if fit["significant"] else " "
            lines.append(
                f"{mark} {fit['classification']}: "
                f"VAF={fit['td_vaf']:.2f}, "
                rf"$R^2$={fit['freq_r2']:.2f}"
            )
    elif mean_fit is not None and np.isfinite(mean_fit["alpha"]):
        lines += [
            f"classification: {classification_median}",
            rf"median $\alpha$ = {alpha_median:+.3f}",
            f"G = {mean_fit['G']:+.3g}",
            rf"$\tau$ = {mean_fit['tau']:.3f} s",
        ]
    if stats is not None:
        lines += [
            f"peak lag: {stats['peak_lag_sec']:.3f} s",
            f"peak localization: {stats['peak_localization']:.3f}",
        ]
    if lines:
        ax.text(
            0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            va='top', ha='left', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    ax.legend(loc='lower right')

    # x' > 0 / x' < 0 panels: same drawing as the all-samples panel (thin
    # per-segment IRFs, thick mean), plus the all-samples mean IRF (dashed
    # black) as a reference. Orange / aqua were checked for colour-vision
    # separation against the all-samples steelblue; titles and legends name
    # each condition too.
    if split is not None:
        lp_txt = (f"{split['lp_hz']:g} Hz low-pass"
                  if split['lp_hz'] and split['lp_hz'] > 0 else "no smoothing")
        xname = split["split_name"]
        for a, key, sym, verb, color in (
                (ax_pos, "pos", ">", "increasing", "#eb6834"),
                (ax_neg, "neg", "<", "decreasing", "#1baf7a")):
            s = split[key]
            for irf in s["irfs"]:
                a.plot(lag_sec, irf, color=color, alpha=0.35, linewidth=1)
            lbl = f"Mean IRF, x' {sym} 0 ({vaf_term} = {s['full_vaf']:.3g}"
            if cv_vaf and s["cv_vaf"].size:
                lbl += f"; CV VAF = {np.nanmedian(s['cv_vaf']):.3g}"
            lbl += ")"
            a.plot(lag_sec, s["mean_irf"], color=color, linewidth=3,
                   label=lbl)
            a.plot(lag_sec, mean_irf, color='black', linewidth=1.5,
                   linestyle='--', label="Mean IRF, all samples")
            a.axhline(0, color='0.7', linewidth=1)
            a.axvline(0, color='0.7', linewidth=1, linestyle='--')
            a.set_xlim(lag_sec[0], lag_sec[-1])
            a.set_xlabel("Lag (s)")
            if a is ax_neg:
                a.tick_params(labelleft=False)   # shares ax_pos's y axis
            else:
                a.set_ylabel("IRF")
            a.set_title(
                f"x' {sym} 0: {xname} {verb}\n"
                f"{s['frac']:.0%} of samples (x' after {lp_txt}), "
                f"n={len(s['irfs'])}")
            info = [f"r vs all-samples IRF: {s['r_vs_all']:.3f}"]
            if np.isfinite(s.get("alpha_median", np.nan)):
                info.append(rf"median $\alpha$ = {s['alpha_median']:+.3f} "
                            rf"(all samples: {alpha_median:+.3f})")
            if s["stats"] is not None:
                info += [
                    f"peak lag: {s['stats']['peak_lag_sec']:.3f} s",
                    f"peak localization: "
                    f"{s['stats']['peak_localization']:.3f}",
                ]
            a.text(0.02, 0.98, "\n".join(info), transform=a.transAxes,
                   va='top', ha='left', fontsize=9,
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            a.legend(loc='lower right', fontsize=9)

    # Narrow swarm panels: fit quality and the fitted parameters (per-segment
    # actual values, with the median and IQR marked).
    if fit_model and three_alpha:
        # Three-model column: each panel compares the three fixed-alpha models
        # (integral / pass-through / derivative) with one swarm per model at
        # three x positions, coloured per model. Panels cover the fitted values
        # (G, tau, omega_L) and the two fit-quality measures (freq R^2, VAF).
        quality_panels = [
            (ax_r2,  "G",       r"$G$ (gain)"),
            (ax_amp, "tau",     r"$\tau$ (s)"),
            (ax_tau, "omega_L", r"$\omega_L$ (rad/s)"),
            (ax_om,  "freq_r2", r"freq $R^2$"),
            (ax_t0,  "td_vaf",  r"VAF"),
        ]
        centers = [-0.33, 0.0, 0.33]
        for pi, (a, key, ttl) in enumerate(quality_panels):
            for mi, seg in enumerate(alpha_seg_fits):
                _swarm(a, seg[key], color=THREE_ALPHA_MODELS[mi][2],
                       x_center=centers[mi], width=0.28, seed=1 + pi * 3 + mi)
            a.tick_params(axis='y', labelsize=8)
            a.set_title(ttl, fontsize=9)
            a.set_xlim(-0.6, 0.6)
            a.set_xticks(centers)
            a.set_xticklabels(["-1", "0", "+1"], fontsize=7)
        ax_t0.set_xlabel(r"fixed $\alpha$", fontsize=8)
    elif fit_model:
        # Alpha panel: the real per-chunk alphas ("data") beside the time-shuffled
        # null ("shuffled"), with a two-sided Mann-Whitney U test between them.
        _swarm(ax_r2, fit_alpha, color='tab:green', x_center=-0.2,
               width=0.28, seed=1)
        _swarm(ax_r2, fit_alpha_shuf, color='0.6', x_center=0.2,
               width=0.28, seed=201)
        a_real = np.asarray(fit_alpha, dtype=float)
        a_real = a_real[np.isfinite(a_real)]
        a_shuf = np.asarray(fit_alpha_shuf, dtype=float)
        a_shuf = a_shuf[np.isfinite(a_shuf)]
        med_str = f"med={np.median(a_real):.3g}" if a_real.size else "med=n/a"
        if a_real.size and a_shuf.size:
            try:
                U, p = mannwhitneyu(a_real, a_shuf, alternative='two-sided')
                a_title = rf"$\alpha$ ({med_str}): U={U:.0f}, {_p_str(p)}"
            except ValueError:
                a_title = rf"$\alpha$ ({med_str})"
        else:
            a_title = rf"$\alpha$ ({med_str})"
        ax_r2.set_title(a_title, fontsize=9)
        ax_r2.tick_params(axis='y', labelsize=8)
        ax_r2.set_xlim(-0.6, 0.6)
        ax_r2.set_xticks([-0.2, 0.2])
        ax_r2.set_xticklabels(['data', 'shuffled'], fontsize=7)

        # Alpha-distance panel (replaces the freq R^2 panel): |alpha - median|
        # for the real chunks ("data") vs the shuffled chunks' distance to the
        # same real median ("shuffled"), with a two-sided Mann-Whitney U test.
        # Small "data" distances relative to the shuffled null indicate a
        # consistent, well-determined alpha.
        _swarm(ax_t0, fit_alpha_dist, color='tab:orange', x_center=-0.2,
               width=0.28, seed=3)
        _swarm(ax_t0, fit_alpha_dist_shuf, color='0.6', x_center=0.2,
               width=0.28, seed=203)
        d_real = np.asarray(fit_alpha_dist, dtype=float)
        d_real = d_real[np.isfinite(d_real)]
        d_shuf = np.asarray(fit_alpha_dist_shuf, dtype=float)
        d_shuf = d_shuf[np.isfinite(d_shuf)]
        iqr_str = f"IQR={alpha_iqr:.3g}" if np.isfinite(alpha_iqr) else "IQR=n/a"
        if d_real.size and d_shuf.size:
            try:
                U, p = mannwhitneyu(d_real, d_shuf, alternative='two-sided')
                d_title = rf"$|\Delta\alpha|$ ({iqr_str}): U={U:.0f}, {_p_str(p)}"
            except ValueError:
                d_title = rf"$|\Delta\alpha|$ ({iqr_str})"
        else:
            d_title = rf"$|\Delta\alpha|$ ({iqr_str})"
        ax_t0.set_title(d_title, fontsize=9)
        ax_t0.tick_params(axis='y', labelsize=8)
        ax_t0.set_xlim(-0.6, 0.6)
        ax_t0.set_xticks([-0.2, 0.2])
        ax_t0.set_xticklabels(['data', 'shuffled'], fontsize=7)
        d_bottom, _ = ax_t0.get_ylim()
        if d_bottom > 0:
            ax_t0.set_ylim(bottom=0)

        panels = [
            (ax_amp, fit_G,     'tab:purple', r"$G$ (gain)"),
            (ax_tau, fit_tau,   'tab:blue',   r"$\tau$ (s)"),
            (ax_om,  fit_wL,    'tab:red',    r"$\omega_L$ (rad/s)"),
        ]
        for i, (a, act, color, ttl) in enumerate(panels):
            _swarm(a, act, color=color, x_center=0.0, seed=2 + i)
            a.tick_params(axis='y', labelsize=8)
            med = np.nanmedian(act) if np.size(act) else np.nan
            a.set_title(f"{ttl}  (med={med:.3g})", fontsize=9)
            a.set_xlim(-0.6, 0.6)
            a.set_xticks([])
            bottom, top = a.get_ylim()
            if bottom > 0:
                a.set_ylim(bottom=0)
            elif top < 0:
                a.set_ylim(top=0)

    if fit_model:
        # Energy-error panel over the top of the parameter-swarm column:
        # normalized energy error D_E = sqrt(sum((h_k-mean)^2)/sum(h_k^2)) of
        # each chunk's raw IRF vs. the mean IRF ("data"), beside the same error
        # for time-shuffled-output IRFs ("shuffled"). A two-sided Mann-Whitney
        # U test between the two per-chunk distributions is reported in the
        # title.
        _swarm(ax_de, real_de, color='tab:blue', x_center=-0.2,
               width=0.28, seed=101)
        _swarm(ax_de, shuf_de, color='0.6', x_center=0.2,
               width=0.28, seed=102)
        real_finite = np.asarray(real_de, dtype=float)
        real_finite = real_finite[np.isfinite(real_finite)]
        shuf_finite = np.asarray(shuf_de, dtype=float)
        shuf_finite = shuf_finite[np.isfinite(shuf_finite)]
        if real_finite.size and shuf_finite.size:
            try:
                U, p = mannwhitneyu(real_finite, shuf_finite,
                                    alternative='two-sided')
                de_title = rf"$D_E$: U={U:.0f}, {_p_str(p)}"
            except ValueError:
                de_title = r"$D_E$"
        else:
            de_title = r"$D_E$"
        ax_de.set_title(de_title, fontsize=9)
        ax_de.set_ylabel(r"$D_E$", fontsize=8)
        ax_de.set_xlim(-0.6, 0.6)
        ax_de.set_xticks([-0.2, 0.2])
        ax_de.set_xticklabels(['data', 'shuffled'], fontsize=7)
        ax_de.tick_params(axis='y', labelsize=8)
        de_bottom, _ = ax_de.get_ylim()
        if de_bottom > 0:
            ax_de.set_ylim(bottom=0)

        # Bode column: frequency response of the raw IRFs (thin steelblue
        # segments, thick black mean) and of the fitted model (dashed green),
        # matching the time-domain line styles. Magnitude (log-log) on top,
        # phase (unwrapped, semilog-x) below.
        f_nyq = samp_rate / 2.0
        f_min = max(samp_rate / (2.0 * n_lags), 0.05)
        # Extend the drawn curves down to the low edge of the band the model was
        # fit over, so the shaded fit band and the alpha-estimation window sit
        # under the IRF curves. Below the kernel resolution (samp_rate/(2*n_lags))
        # the IRF DTFT is leakage-limited, but it is still drawn for comparison.
        if mean_fit is not None and np.isfinite(mean_fit.get("f_lo", np.nan)):
            f_min = min(f_min, float(mean_fit["f_lo"]))
        fb = np.logspace(np.log10(f_min), np.log10(f_nyq), 300)
        for irf in irfs:
            Hs = _irf_freq_response(irf, lag_samples, samp_rate, fb)
            ax_bmag.loglog(fb, np.abs(Hs), color='steelblue',
                           alpha=0.35, linewidth=1)
        Hmean = _irf_freq_response(mean_irf, lag_samples, samp_rate, fb)
        ax_bmag.loglog(fb, np.abs(Hmean), color='black', linewidth=2,
                       label='Raw IRF')
        ax_bphase.semilogx(fb, np.degrees(np.unwrap(np.angle(Hmean))),
                           color='black', linewidth=2)

        if three_alpha:
            # Overlay the three fixed-alpha model transfer functions, one colour
            # each, drawing only the significant ones (VAF > signif_vaf).
            band_shaded = False
            for fit in alpha_fits:
                if not fit["significant"] or not np.isfinite(fit["alpha"]):
                    continue
                Hfit = fractional_tf_model(
                    2.0 * np.pi * fb, fit["G"], fit["tau"], fit["alpha"],
                    fit["omega_L"], fit["omega_0"], fit["omega_H"],
                    m=fit.get("m", 1.0))
                ax_bmag.loglog(fb, np.abs(Hfit), color=fit["color"],
                               linewidth=2, linestyle='--',
                               label=fit["classification"])
                ax_bphase.semilogx(fb, np.degrees(np.unwrap(np.angle(Hfit))),
                                   color=fit["color"], linewidth=2,
                                   linestyle='--')
                # Shade the fitted band once (identical across models).
                if not band_shaded and np.isfinite(fit.get("f_lo", np.nan)):
                    for a in (ax_bmag, ax_bphase):
                        a.axvspan(fit["f_lo"], fit["f_hi"],
                                  color='0.85', alpha=0.5, zorder=0)
                    band_shaded = True
        elif mean_fit is not None and np.isfinite(mean_fit["alpha"]):
            Hfit = fractional_tf_model(
                2.0 * np.pi * fb, mean_fit["G"], mean_fit["tau"],
                mean_fit["alpha"], mean_fit["omega_L"], mean_fit["omega_0"],
                mean_fit["omega_H"], m=mean_fit.get("m", 1.0))
            ax_bmag.loglog(fb, np.abs(Hfit), color='green', linewidth=2,
                           linestyle='--', label='Fractional fit')
            ax_bphase.semilogx(fb, np.degrees(np.unwrap(np.angle(Hfit))),
                               color='green', linewidth=2, linestyle='--')
            # Shade the frequency band the model was actually fit over.
            if np.isfinite(mean_fit.get("f_lo", np.nan)):
                for a in (ax_bmag, ax_bphase):
                    a.axvspan(mean_fit["f_lo"], mean_fit["f_hi"],
                              color='0.85', alpha=0.5, zorder=0)
            # Highlight, on |H|, the frequency window actually used to estimate
            # alpha (the power-law window). NaN when alpha fell back to the
            # overall-slope estimate (no single power-law window).
            a_lo, a_hi = (mean_fit.get("alpha_f_lo", np.nan),
                          mean_fit.get("alpha_f_hi", np.nan))
            if np.isfinite(a_lo) and np.isfinite(a_hi) and a_hi > a_lo:
                ax_bmag.axvspan(a_lo, a_hi, color='green', alpha=0.15,
                                zorder=0.5, label=r'$\alpha$ estimation range')
                # Pure power-law reference: a straight line of slope alpha,
                # anchored to the mean IRF |H| at the band centre. Unlike the
                # bent parametric model, this has exactly slope alpha and shares
                # the axes with the data, so it is immune to log-log aspect
                # distortion and shows directly whether alpha matches the curve.
                f_anchor = float(np.sqrt(a_lo * a_hi))
                mag_anchor = np.abs(_irf_freq_response(
                    mean_irf, lag_samples, samp_rate, np.array([f_anchor]))[0])
                f_line = np.logspace(np.log10(a_lo), np.log10(a_hi), 50)
                mag_line = mag_anchor * (f_line / f_anchor) ** mean_fit["alpha"]
                ax_bmag.loglog(f_line, mag_line, color='red', linewidth=1.5,
                               linestyle=':',
                               label=rf'slope $\alpha$={mean_fit["alpha"]:+.2f}')

        ax_bmag.set_title("Bode", fontsize=9)
        ax_bmag.set_ylabel("|H|", fontsize=8)
        ax_bmag.tick_params(labelsize=7)
        ax_bmag.grid(True, which='both', alpha=0.2)
        ax_bmag.legend(fontsize=7, loc='best')
        ax_bphase.set_ylabel("phase (deg)", fontsize=8)
        ax_bphase.set_xlabel("Frequency (Hz)", fontsize=8)
        ax_bphase.tick_params(labelsize=7)
        ax_bphase.grid(True, which='both', alpha=0.2)
    else:
        fig.tight_layout()

    if save_pdf or save_png:
        stem = Path(file_name).stem
        pdf_name = f"{stem}_{in_name}_{out_name}_IRF_segs.pdf"

        if save_dir is None:
            pdf_path = Path(pdf_name)
        else:
            pdf_path = Path(save_dir) / pdf_name

        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)


    fits = {
        "alpha": fit_alpha, "G": fit_G, "tau": fit_tau,
        "omega_L": fit_wL, "freq_r2": fit_r2,
        "alpha_shuffled": fit_alpha_shuf,
        # Per-chunk |alpha - median(alpha)| (real "data") and the shuffled null's
        # distance to that same real median (drawn as the |Delta alpha| swarm).
        "alpha_dist": fit_alpha_dist,
        "alpha_dist_shuffled": fit_alpha_dist_shuf,
        # IQR of the per-chunk alphas (= IQR of delta alpha): the alpha
        # consistency metric reported in the plots/summaries in place of freq R^2.
        "alpha_iqr": alpha_iqr,
        # The Q1/Q3 alpha quartiles behind that IQR (for the by-subject whiskers).
        "alpha_q1": alpha_q1,
        "alpha_q3": alpha_q3,
        # Representative alpha (median of per-chunk alphas) and its classification,
        # used in place of the full-signal ("mean") fit alpha everywhere it is
        # reported/plotted.
        "alpha_median": alpha_median,
        "classification_median": classification_median,
        "mean_fit": mean_fit,
        "alpha_fits": alpha_fits,
        "full_vaf": full_vaf,
        "cv_vaf": cv_vafs,
        # Reconstructed output signals (original units) used to score the VAFs:
        # 'recon' is the full-signal in-sample prediction, 'recon_cv' the
        # concatenated leave-one-segment-out prediction (None unless cv_vaf).
        "recon": recon_full,
        "recon_cv": recon_cv,
        "energy_error": real_de,
        "energy_error_shuffled": shuf_de,
        "energy_error_pooled": pooled_de_real,
        "energy_error_pooled_shuffled": pooled_de_shuf,
        # Kept for the pooled IRF-shape summary (plot_irf_shape_summary): the
        # per-chunk and mean IRFs plus the axis parameters needed to redraw the
        # IRF and its Bode magnitude.
        "irfs": irfs,
        "mean_irf": mean_irf,
        "samp_rate": samp_rate,
        "n_lags": n_lags,
        "stats": stats,
        # x' > 0 / x' < 0 conditional IRFs (None unless split_deriv).
        "split": split,
    }
    return irfs, mean_irf, full_irf, full_vaf, fits


# Subject -> point colour for the pooled summary scatter.
SUBJECT_COLORS = {
    "Arthur": "tab:orange",
    "Greyson": "tab:blue",
    "Grayson": "tab:blue",
    "Pop": "tab:green",
    "Tot": "tab:purple",
}

# alpha classification thresholds (see classify_alpha): integral < -0.5,
# pass-through < 0.3, partially-derivative < 0.8, derivative otherwise.
ALPHA_BOUNDARIES = (-0.5, 0.3, 0.8)


def _target_base(out_name):
    """Pairing key for a target name: strips a leading 'pos_'/'vel_' or a
    trailing '_pos'/'_vel' so position and velocity of the same target match
    (pos_X<->vel_X, pos_FE<->vel_FE, index<->index_vel)."""
    low = str(out_name).lower()
    if low.startswith("pos_") or low.startswith("vel_"):
        return out_name[4:]
    if low.endswith("_pos") or low.endswith("_vel"):
        return out_name[:-4]
    return out_name


def plot_irf_shape_summary(records, save_dir=None, save_pdf=True,
                           save_png=None, file_name="irf_shape_summary",
                           title="Pooled IRF shapes",
                           n_cols=4, n_rows_max=3):
    """Pooled grid of IRF shapes, one subplot per analysis.

    ``records`` is the list of dicts pooled by the CLI's ``_record_analysis``;
    each subplot uses these keys (analyses that lack ``irfs`` are skipped):
      ``irfs``      -- per-chunk IRF kernels, shape (n_chunks, 2*n_lags+1),
      ``mean_irf``  -- mean IRF, shape (2*n_lags+1,),
      ``samp_rate`` / ``n_lags`` -- to build the lag / frequency axes,
      ``fit``       -- the full-signal free-alpha fractional fit dict (for the
                       Bode-magnitude inset; may be None or non-finite),
      ``energy_error`` / ``energy_error_shuffled`` -- per-chunk normalized IRF
                       energy errors D_E, real vs. time-shuffled null (for the
                       bottom-right inset),
      ``cv_vaf``    -- median cross-validated VAF (annotated top-right),
      ``title``     -- the first line of the individual figure's title, with the
                       subject name abbreviated to its first two letters.

    Each record's cell is a subfigure whose title (spanning both halves) is the
    abbreviated first line of the individual figure's title. The left half is
    the IRF panel: the per-chunk IRFs (thin steelblue), the mean IRF (thick
    black) and a dashed vertical line at zero lag, with the median
    cross-validated VAF written in its top-left corner. The right half stacks
    two panels: on top, the Bode-magnitude panel used for the alpha fit
    (per-chunk |H|, mean |H|, dashed green model, shaded fit band) with no
    legend, the x-axis clamped to the frequency range of the curves (plus a
    little padding) and the fitted alpha value annotated; below it, the
    per-chunk energy-error distribution D_E (data vs. time-shuffled null) with a
    Mann-Whitney U test reported over the two. All D_E panels share a common
    y-range (across every page) so they are directly comparable.

    At most ``n_cols`` record groups are placed horizontally and ``n_rows_max``
    rows vertically per figure; any overflow continues on additional figures
    (saved as ``<file_name>_2``, ``<file_name>_3``, ...). Returns the list of
    Figures (or None if there is nothing to plot).
    """
    recs = [r for r in records
            if r.get("irfs") is not None and np.size(r.get("irfs"))
            and r.get("mean_irf") is not None]
    if not recs:
        print("plot_irf_shape_summary: no records with IRFs to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    def _render_record(sf, r):
        """Draw one record into subfigure ``sf``; return its D_E axes."""
        # Split this record's cell: IRF on the left half (full height), and the
        # |H| panel (top) stacked over the energy-error panel (bottom) on the
        # right half. The subfigure title spans both halves.
        sf.suptitle(r.get("title", ""), fontsize=9)
        gs = sf.add_gridspec(2, 2, width_ratios=[1.0, 1.0])
        ax = sf.add_subplot(gs[:, 0])     # IRF, left half
        ax_h = sf.add_subplot(gs[0, 1])   # |H|, top-right
        axde = sf.add_subplot(gs[1, 1])   # energy error, bottom-right

        irfs = np.asarray(r["irfs"], dtype=float)
        mean_irf = np.asarray(r["mean_irf"], dtype=float).ravel()
        samp_rate = float(r.get("samp_rate", 30.0))
        n_lags = int(r.get("n_lags", (mean_irf.size - 1) // 2))
        lag_samples = np.arange(-n_lags, n_lags + 1)
        lag_sec = lag_samples / samp_rate

        # IRF panel: per-chunk IRFs, mean IRF, dashed zero-lag line only.
        for h in irfs:
            ax.plot(lag_sec, h, color='steelblue', alpha=0.35, linewidth=1)
        ax.plot(lag_sec, mean_irf, color='black', linewidth=2)
        ax.axvline(0, color='0.7', linewidth=1, linestyle='--')
        ax.set_xlim(lag_sec[0], lag_sec[-1])
        ax.set_ylabel("IRF", fontsize=8)
        ax.set_xlabel("Lag (s)", fontsize=8)
        ax.tick_params(labelsize=7)

        # Cross-validated VAF, top-left corner of the IRF panel.
        cv = r.get("cv_vaf", np.nan)
        cv_str = f"CV VAF = {cv:.3g}" if np.isfinite(cv) else "CV VAF = n/a"
        ax.text(0.02, 0.98, cv_str, transform=ax.transAxes,
                ha='left', va='top', fontsize=7,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # |H| panel (top-right): the Bode magnitude used for the alpha fit,
        # without a legend. Same frequency grid as the individual figure, extended
        # down to the low edge of the fitted band so the shaded fit / alpha bands
        # sit under the drawn curves.
        f_nyq = samp_rate / 2.0
        f_min = max(samp_rate / (2.0 * n_lags), 0.05)
        _fit = r.get("fit")
        if _fit is not None and np.isfinite(_fit.get("f_lo", np.nan)):
            f_min = min(f_min, float(_fit["f_lo"]))
        fb = np.logspace(np.log10(f_min), np.log10(f_nyq), 300)
        for h in irfs:
            Hs = _irf_freq_response(h, lag_samples, samp_rate, fb)
            ax_h.loglog(fb, np.abs(Hs), color='steelblue',
                        alpha=0.35, linewidth=0.8)
        Hmean = _irf_freq_response(mean_irf, lag_samples, samp_rate, fb)
        ax_h.loglog(fb, np.abs(Hmean), color='black', linewidth=1.5)

        fit = r.get("fit")
        if fit is not None and np.isfinite(fit.get("alpha", np.nan)):
            Hfit = fractional_tf_model(
                2.0 * np.pi * fb, fit["G"], fit["tau"], fit["alpha"],
                fit["omega_L"], fit["omega_0"], fit["omega_H"],
                m=fit.get("m", 1.0))
            ax_h.loglog(fb, np.abs(Hfit), color='green', linewidth=1.5,
                        linestyle='--')
            if np.isfinite(fit.get("f_lo", np.nan)):
                ax_h.axvspan(fit["f_lo"], fit["f_hi"],
                             color='0.85', alpha=0.5, zorder=0)
            # Highlight the frequency window used to estimate alpha (power-law).
            _al, _ah = fit.get("alpha_f_lo", np.nan), fit.get("alpha_f_hi", np.nan)
            if np.isfinite(_al) and np.isfinite(_ah) and _ah > _al:
                ax_h.axvspan(_al, _ah, color='green', alpha=0.15, zorder=0.5)
                # Straight slope-alpha reference on the mean IRF |H| (see the
                # individual figure); no legend on the summary panels.
                f_anchor = float(np.sqrt(_al * _ah))
                mag_anchor = np.abs(_irf_freq_response(
                    mean_irf, lag_samples, samp_rate, np.array([f_anchor]))[0])
                f_line = np.logspace(np.log10(_al), np.log10(_ah), 50)
                mag_line = mag_anchor * (f_line / f_anchor) ** fit["alpha"]
                ax_h.loglog(f_line, mag_line, color='red', linewidth=1.2,
                            linestyle=':')
            # Representative (median per-chunk) alpha and the alpha consistency
            # metric (IQR of the per-chunk alphas), annotated on the |H| panel.
            # The |H| curve above still uses the full-signal parametric fit.
            _a_iqr = r.get("alpha_iqr", np.nan)
            if _a_iqr is None:
                _a_iqr = np.nan
            _a_med = r.get("alpha_median", fit.get("alpha", np.nan))
            if _a_med is None:
                _a_med = fit.get("alpha", np.nan)
            ax_h.text(0.03, 0.03,
                      rf"median $\alpha$={_a_med:+.2f}, "
                      rf"IQR $\alpha$={_a_iqr:.2g}",
                      transform=ax_h.transAxes, ha='left', va='bottom',
                      fontsize=6,
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Clamp x to the frequency range of the curves, with a little padding.
        pad = (fb[-1] / fb[0]) ** 0.02
        ax_h.set_xlim(fb[0] / pad, fb[-1] * pad)
        ax_h.set_ylabel("|H|", fontsize=7)
        ax_h.tick_params(labelsize=6)
        ax_h.grid(True, which='both', alpha=0.2)

        # Energy-error panel (bottom-right): per-chunk D_E of the raw IRFs vs.
        # the mean IRF ("data") beside the same for time-shuffled outputs
        # ("shuf"), with a two-sided Mann-Whitney U test reported over them.
        real_de = np.asarray(r.get("energy_error"), dtype=float).ravel()
        shuf_de = np.asarray(r.get("energy_error_shuffled"), dtype=float).ravel()
        _swarm(axde, real_de, color='tab:blue', x_center=-0.2,
               width=0.28, seed=101)
        _swarm(axde, shuf_de, color='0.6', x_center=0.2,
               width=0.28, seed=102)
        real_finite = real_de[np.isfinite(real_de)]
        shuf_finite = shuf_de[np.isfinite(shuf_de)]
        if real_finite.size and shuf_finite.size:
            try:
                U, p = mannwhitneyu(real_finite, shuf_finite,
                                    alternative='two-sided')
                de_title = rf"$D_E$: U={U:.0f}, {_p_str(p)}"
            except ValueError:
                de_title = r"$D_E$"
        else:
            de_title = r"$D_E$"
        axde.set_title(de_title, fontsize=7)
        axde.set_xlim(-0.6, 0.6)
        axde.set_xticks([-0.2, 0.2])
        axde.set_xticklabels(['data', 'shuf'], fontsize=6)
        axde.tick_params(axis='y', labelsize=6)
        return axde

    # Shared y-range for every D_E panel, across all pages, so the energy-error
    # distributions are directly comparable everywhere.
    de_values = []
    for r in recs:
        re_ = np.asarray(r.get("energy_error"), dtype=float).ravel()
        sh_ = np.asarray(r.get("energy_error_shuffled"), dtype=float).ravel()
        de_values.extend(re_[np.isfinite(re_)].tolist())
        de_values.extend(sh_[np.isfinite(sh_)].tolist())
    de_ylim = None
    if de_values:
        arr = np.asarray(de_values, dtype=float)
        y_lo = min(0.0, float(arr.min()))
        y_hi = float(arr.max())
        span = y_hi - y_lo
        de_ylim = (y_lo, y_hi + (0.05 * span if span > 0 else 1.0))

    # Paginate: at most ``n_cols`` groups horizontally and ``n_rows_max`` rows
    # per figure; overflow continues on a new figure.
    n = len(recs)
    n_cols = int(min(n_cols, n))
    per_page = n_cols * int(n_rows_max)
    n_pages = int(np.ceil(n / per_page))

    figs = []
    for page in range(n_pages):
        page_recs = recs[page * per_page:(page + 1) * per_page]
        n_page = len(page_recs)
        cols = int(min(n_cols, n_page))
        rows = int(np.ceil(n_page / cols))
        fig = plt.figure(figsize=(4.8 * cols, 3.4 * rows),
                         constrained_layout=True)
        # One subfigure per record, so its title spans both halves of the cell.
        subfigs = fig.subfigures(rows, cols, squeeze=False)

        de_axes = []
        for idx, r in enumerate(page_recs):
            row, col = divmod(idx, cols)
            de_axes.append(_render_record(subfigs[row, col], r))

        if de_ylim is not None:
            for a in de_axes:
                a.set_ylim(*de_ylim)

        page_title = title if n_pages == 1 else f"{title} ({page + 1}/{n_pages})"
        fig.suptitle(page_title)

        if save_pdf or save_png:
            stem = file_name if n_pages == 1 else f"{file_name}_{page + 1}"
            pdf_path = Path(stem) if save_dir is None \
                else Path(save_dir) / stem
            _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

        plt.show()
        figs.append(fig)

    return figs


def plot_metrics_summary(records, save_dir=None, save_pdf=True, save_png=None,
                         file_name="metrics_summary",
                         title="Pooled metrics summary",
                         signif_vaf=0.05, show_alpha_iqr=False):
    """Pooled metrics summary across every analysis in the run.

    Panel 1 -- cross-validated VAF, as swarms grouped by subject on the x-axis
    with separate position and velocity swarms in each subject group. A red
    dashed line marks the ``signif_vaf`` significance threshold (the CV-VAF
    cutoff the by-subject alpha swarm uses to decide which datasets are shown).
    Panel 2 -- pooled energy error D_E (across chunks) per IRF, as two swarms:
    the real data (``D_E = sqrt( sum_k ||h_k - mean||^2 / sum_k ||h_k||^2 )``
    over each IRF's chunks) beside the pooled time-shuffled null.
    Panel 3 (optional, ``show_alpha_iqr=True``) -- alpha consistency: the IQR of
    the per-chunk alphas (= IQR of delta alpha; small = a consistent,
    well-determined alpha), grouped the same way as panel 1 (subject x motion).
    Off by default, so the figure has two panels unless requested. When shown,
    panels 1 and 3 report the overall pooled median plus the position-only and
    velocity-only medians in their titles.

    ``records`` is the list pooled by the CLI's ``_record_analysis`` (keys
    ``subject``, ``motion``, ``cv_vaf``, ``alpha_iqr``, ``irfs`` / ``mean_irf``
    and ``energy_error_pooled_shuffled``). Returns the Figure (or None).
    """
    from matplotlib.lines import Line2D

    recs = list(records or [])
    if not recs:
        print("plot_metrics_summary: no records to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    def _alpha_iqr(r):
        # IQR of the per-chunk alphas (= IQR of delta alpha): small -> consistent.
        v = r.get("alpha_iqr", np.nan)
        return float(v) if v is not None else np.nan

    _pooled_de = _record_pooled_de   # pooled real D_E per record (shared helper)

    def _median(vals):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        return float(np.median(arr)) if arr.size else np.nan

    ncols = 3 if show_alpha_iqr else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.0 * ncols, 5), squeeze=False)
    axes = axes[0]
    ax1, ax2 = axes[0], axes[1]
    ax3 = axes[2] if show_alpha_iqr else None

    subject_order = ["Arthur", "Greyson", "Pop", "Tot"]
    present = {r.get("subject") for r in recs}
    subjects = [s for s in subject_order if s in present]
    subjects += sorted(s for s in present
                       if s and s not in subject_order)
    motions = ["position", "velocity"]
    motion_colors = {"position": "tab:blue", "velocity": "tab:orange"}
    motion_offsets = {"position": -0.2, "velocity": 0.2}

    def _grouped_swarm(ax, valfn, seed0):
        """Draw subject x motion swarms; return (position vals, velocity vals)."""
        by_motion = {"position": [], "velocity": []}
        for i, subj in enumerate(subjects):
            for mi, m in enumerate(motions):
                vals = [valfn(r) for r in recs
                        if r.get("subject") == subj and r.get("motion") == m]
                _swarm(ax, vals, color=motion_colors[m],
                       x_center=i + motion_offsets[m], width=0.28,
                       seed=seed0 + i * 2 + mi, med_frac=0.5)
                by_motion[m].extend(vals)
        ax.set_xticks(range(len(subjects)))
        # Subject labels as their first two letters, capitalized (Arthur -> Ar).
        ax.set_xticklabels([s[:2].capitalize() for s in subjects], fontsize=9)
        ax.set_xlim(-0.6, len(subjects) - 0.4)
        return by_motion["position"], by_motion["velocity"]

    def _medians_line(pos_vals, vel_vals):
        """`med=... (pos=..., vel=...)` line for a subplot title."""
        return (rf"med={_median(pos_vals + vel_vals):.3g} "
                rf"(pos={_median(pos_vals):.3g}, vel={_median(vel_vals):.3g})")

    # --- Panel 1: CV VAF grouped by subject, split by target motion ----------
    pos1, vel1 = _grouped_swarm(ax1, lambda r: r.get("cv_vaf", np.nan), seed0=1)
    ax1.axhline(0, color='0.7', linewidth=1)
    # Significance threshold on the cross-validated VAF (the cutoff the
    # by-subject alpha swarm uses to decide which datasets are shown).
    ax1.axhline(signif_vaf, color='red', linestyle='--', linewidth=1.2)
    ax1.set_ylabel("Cross-validated VAF (median over segments)")
    # Median CV VAF over just the points that lie above the significance
    # threshold (the datasets the by-subject alpha swarm actually keeps).
    _above = [v for v in (pos1 + vel1) if np.isfinite(v) and v > signif_vaf]
    _above_str = (rf"med(> {signif_vaf:g})={_median(_above):.3g} (n={len(_above)})"
                  if _above else rf"med(> {signif_vaf:g})=n/a")
    ax1.set_title("CV VAF by subject and motion\n"
                  + _medians_line(pos1, vel1) + "\n" + _above_str)
    handles = [Line2D([0], [0], marker='o', linestyle='none',
                      markerfacecolor=motion_colors[m], markeredgecolor='none',
                      markersize=8, label=m) for m in motions]
    handles.append(Line2D([0], [0], color='red', linestyle='--', linewidth=1.2,
                          label=f'signif VAF = {signif_vaf:g}'))
    ax1.legend(handles=handles, title="Target", fontsize=8, title_fontsize=9)

    # --- Panel 2: pooled D_E per IRF, real vs. time-shuffled null ------------
    de_vals = [_pooled_de(r) for r in recs]
    shuf_vals = [r.get("energy_error_pooled_shuffled", np.nan) for r in recs]
    _swarm(ax2, de_vals, color='black', x_center=-0.2, width=0.28, seed=12,
           med_frac=0.5)
    _swarm(ax2, shuf_vals, color='0.6', x_center=0.2, width=0.28, seed=13,
           med_frac=0.5)
    ax2.set_xticks([-0.2, 0.2])
    ax2.set_xticklabels(['data', 'shuffled'])
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylabel(r"Pooled $D_E$ (across chunks)")
    # Two-sided Mann-Whitney U test between the real and shuffled pooled D_E.
    de_fin = np.asarray(de_vals, dtype=float)
    de_fin = de_fin[np.isfinite(de_fin)]
    shuf_fin = np.asarray(shuf_vals, dtype=float)
    shuf_fin = shuf_fin[np.isfinite(shuf_fin)]
    de_title = (rf"Pooled $D_E$ per IRF "
                rf"(med={_median(de_vals):.3g} vs {_median(shuf_vals):.3g})")
    if de_fin.size and shuf_fin.size:
        try:
            U, p = mannwhitneyu(de_fin, shuf_fin, alternative='two-sided')
            de_title += "\n" + rf"U={U:.0f}, {_p_str(p)}"
        except ValueError:
            pass
    ax2.set_title(de_title)
    de_bottom, _ = ax2.get_ylim()
    if de_bottom > 0:
        ax2.set_ylim(bottom=0)

    # --- Panel 3 (optional): alpha consistency = IQR of the per-chunk alphas --
    if show_alpha_iqr:
        pos3, vel3 = _grouped_swarm(ax3, _alpha_iqr, seed0=21)
        ax3.axhline(0, color='0.7', linewidth=1)
        ax3.set_ylabel(r"Alpha consistency (IQR $\alpha$)")
        ax3.set_title("Alpha IQR by subject and motion\n"
                      + _medians_line(pos3, vel3))

    fig.suptitle(title)
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    if save_pdf or save_png:
        pdf_path = Path(file_name) if save_dir is None \
            else Path(save_dir) / file_name
        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return fig


def plot_de_histogram_summary(records, save_dir=None, save_pdf=True,
                              save_png=None, file_name="de_histogram_summary",
                              title="Pooled $D_E$ distribution (data vs shuffled)",
                              n_sd=3.0):
    """Histogram version of the pooled-D_E panel (``plot_metrics_summary`` panel 2).

    Duplicates that panel's estimation -- one pooled normalized energy error per
    analysis for the real data (``_record_pooled_de``) and for the time-shuffled
    null (``energy_error_pooled_shuffled``) -- but draws the two as overlaid
    histograms on a single axes instead of two swarms.

    Outliers are estimated on the REAL D_E only (the shuffled null is not
    screened): an analysis counts as an outlier when its pooled D_E lies more
    than ``n_sd`` standard deviations from the mean real D_E. The mean and the
    +-``n_sd`` SD thresholds are drawn as vertical lines, the outliers are marked
    with a red rug along the x-axis, and their count / identity is reported in the
    title and printed to the console. Returns the Figure (or None).
    """
    recs = list(records or [])
    if not recs:
        print("plot_de_histogram_summary: no records to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    # Same two quantities panel 2 draws as swarms: pooled real D_E per IRF and
    # the pooled time-shuffled null per IRF.
    de_all = np.asarray([_record_pooled_de(r) for r in recs], dtype=float)
    shuf_all = np.asarray(
        [r.get("energy_error_pooled_shuffled", np.nan) for r in recs],
        dtype=float)
    de = de_all[np.isfinite(de_all)]
    shuf = shuf_all[np.isfinite(shuf_all)]
    if de.size == 0 and shuf.size == 0:
        print("plot_de_histogram_summary: no finite D_E values to plot.")
        return None

    # Outlier estimate on the real D_E: |D_E - mean| > n_sd * SD. Needs at least
    # two finite real values to have a spread (ddof=1); otherwise no threshold.
    mean_de = float(np.mean(de)) if de.size else np.nan
    sd_de = float(np.std(de, ddof=1)) if de.size > 1 else np.nan
    lo = hi = np.nan
    outlier_mask = np.zeros(de_all.shape, dtype=bool)
    if np.isfinite(sd_de) and sd_de > 0:
        lo, hi = mean_de - n_sd * sd_de, mean_de + n_sd * sd_de
        outlier_mask = np.isfinite(de_all) & (np.abs(de_all - mean_de)
                                              > n_sd * sd_de)
    n_out = int(np.count_nonzero(outlier_mask))

    fig, ax = plt.subplots(figsize=(7.5, 5))

    # Shared bins over both distributions so the histograms are comparable.
    combined = np.concatenate([de, shuf]) if shuf.size else de
    nbins = int(np.clip(round(np.sqrt(max(combined.size, 1))), 5, 30))
    lo_edge, hi_edge = float(np.min(combined)), float(np.max(combined))
    if hi_edge <= lo_edge:                      # all identical -> pad a little
        hi_edge = lo_edge + 1.0
    bins = np.linspace(lo_edge, hi_edge, nbins + 1)

    if shuf.size:
        ax.hist(shuf, bins=bins, color='0.6', alpha=0.55,
                edgecolor='0.4', linewidth=0.5,
                label=f"shuffled (n={shuf.size})")
    if de.size:
        ax.hist(de, bins=bins, color='tab:blue', alpha=0.6,
                edgecolor='k', linewidth=0.5, label=f"data (n={de.size})")

    # Mean and +-n_sd SD thresholds of the real D_E.
    if np.isfinite(mean_de):
        ax.axvline(mean_de, color='k', linewidth=1.5,
                   label=rf"mean $D_E$ = {mean_de:.3g}")
    if np.isfinite(lo):
        for xthr in (lo, hi):
            ax.axvline(xthr, color='red', linestyle='--', linewidth=1.2)
        ax.axvline(hi, color='red', linestyle='--', linewidth=1.2,
                   label=rf"mean $\pm$ {n_sd:g} SD")

    # Red rug marking each real-data outlier along the x-axis.
    if n_out:
        y0 = 0.0
        ax.plot(de_all[outlier_mask], np.full(n_out, y0), linestyle='none',
                marker='|', markersize=18, markeredgewidth=2.0,
                color='red', clip_on=False, zorder=5,
                label=f"outliers (> {n_sd:g} SD): {n_out}")

    ax.set_xlabel(r"Pooled $D_E$ (across chunks)")
    ax.set_ylabel("Count (analyses)")
    sd_str = f"{sd_de:.3g}" if np.isfinite(sd_de) else "n/a"
    ax.set_title(f"{title}\n"
                 rf"data: mean $D_E$={mean_de:.3g}, SD={sd_str}, "
                 f"{n_out} outlier(s) > {n_sd:g} SD")
    ax.legend(fontsize=8)
    de_bottom, _ = ax.get_ylim()
    if de_bottom > 0:
        ax.set_ylim(bottom=0)

    # Console report of which analyses are the real-data D_E outliers.
    if n_out:
        print(f"D_E outliers (> {n_sd:g} SD from mean {mean_de:.4g}, "
              f"SD={sd_de:.4g}):")
        for r, v, is_out in zip(recs, de_all, outlier_mask):
            if is_out:
                label = r.get("title") or (
                    f"{r.get('subject', '?')}: {r.get('in_name', '?')} -> "
                    f"{r.get('out_name', '?')}")
                print(f"  {label}: D_E={v:.4g}")
    else:
        print(f"D_E outliers: none beyond {n_sd:g} SD of the mean real D_E.")

    plt.tight_layout(rect=(0, 0, 1, 0.96))

    if save_pdf or save_png:
        pdf_path = Path(file_name) if save_dir is None \
            else Path(save_dir) / file_name
        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return fig


def report_passthrough_tau(records):
    """Pool the delay ``tau`` of every pass-through model across all analyses and
    print its median and IQR to the console.

    A dataset counts as pass-through when its representative alpha (the median
    per-chunk alpha, ``record["alpha"]``) classifies as ``"pass-through"`` (see
    ``classify_alpha`` / ``ALPHA_BOUNDARIES``). The pooled value is that dataset's
    fitted delay ``record["fit"]["tau"]`` -- the whole-signal fractional fit, i.e.
    the same tau reported on the dataset's figure. Returns the pooled tau array
    (finite values only; possibly empty).
    """
    taus = []
    for r in (records or []):
        a = r.get("alpha", np.nan)
        if not np.isfinite(a) or classify_alpha(a) != "pass-through":
            continue
        tau = (r.get("fit") or {}).get("tau", np.nan)
        if np.isfinite(tau):
            taus.append(float(tau))
    taus = np.asarray(taus, dtype=float)
    if taus.size == 0:
        print("Pass-through tau: no pass-through models to pool.")
        return taus
    med = float(np.median(taus))
    q1, q3 = (float(v) for v in np.percentile(taus, [25, 75]))
    print(f"Pass-through tau (n={taus.size}): median={med:.4g} s, "
          f"IQR={q3 - q1:.4g} s (Q1={q1:.4g} s, Q3={q3:.4g} s)")
    return taus


def plot_alpha_cvvaf_summary(records, save_dir=None, save_pdf=True,
                             save_png=None, file_name="alpha_cvvaf_summary",
                             title="Pooled summary: alpha vs cross-validated VAF"):
    """Pooled summary scatter of alpha vs cross-validated VAF across analyses.

    ``records`` is a list of dicts, one per individual analysis, with keys:
      ``alpha``   -- fitted fractional order (x-axis),
      ``cv_vaf``  -- median leave-one-segment-out cross-validated VAF (y-axis
                     AND marker size),
      ``subject`` -- subject name (marker colour; see ``SUBJECT_COLORS``),
      ``motion``  -- 'position' or 'velocity' (marker shape: circle / square).
    (``vaf`` may also be present but is not used here.)

    Each point encodes: alpha (x), cross-validated VAF (y and size), subject
    (colour) and target kinematic (shape). Records with a non-finite alpha or
    CV VAF are skipped. Returns the Figure (or None).
    """
    from matplotlib.lines import Line2D

    recs = [r for r in records
            if np.isfinite(r.get("alpha", np.nan))
            and np.isfinite(r.get("cv_vaf", np.nan))]
    if not recs:
        print("plot_alpha_cvvaf_summary: no finite records to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    marker_by_motion = {"position": "o", "velocity": "s"}

    # Marker area grows with the cross-validated VAF (clipped to [0, 1]);
    # negative/failed VAFs get the smallest marker.
    s_min, s_max = 30.0, 400.0

    def vaf_to_size(v):
        return s_min + (s_max - s_min) * float(np.clip(v, 0.0, 1.0))

    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    # Connect the position and velocity points of the same analysis (same file,
    # same input, same target axis) with a thin black line; see _target_base.
    pairs = {}
    for r in recs:
        key = (r.get("file_name", ""), r.get("in_name", ""),
               _target_base(r.get("out_name", "")))
        pairs.setdefault(key, {})[r.get("motion", "position")] = r
    for grp in pairs.values():
        if "position" in grp and "velocity" in grp:
            p, v = grp["position"], grp["velocity"]
            ax.plot([p["alpha"], v["alpha"]], [p["cv_vaf"], v["cv_vaf"]],
                    color='k', linewidth=0.8, zorder=2)

    for r in recs:
        color = SUBJECT_COLORS.get(r.get("subject", ""), "0.5")
        marker = marker_by_motion.get(r.get("motion", "position"), "o")
        # marker = "o"
        ax.scatter(r["alpha"], r["cv_vaf"], s=vaf_to_size(r["cv_vaf"]),
                   color=color, marker=marker, alpha=0.75,
                   edgecolor='k', linewidth=0.5, zorder=3)

    ax.axvline(0, color='0.7', linewidth=1, linestyle='--')
    ax.axhline(0, color='0.7', linewidth=1)
    ax.set_xlabel(r"Fractional order $\alpha$  (integral $<0<$ derivative)")
    ax.set_ylabel("Cross-validated VAF (median over segments)")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)

    # --- legends: subject colour, target shape, and VAF size -----------------
    present = {r.get("subject", "") for r in recs}
    subj_handles = []
    for label in ("Arthur", "Greyson", "Pop", "Tot"):
        # Greyson and Grayson are the same subject and share a colour.
        names = {"Greyson", "Grayson"} if label == "Greyson" else {label}
        if present & names:
            subj_handles.append(
                Line2D([0], [0], marker='o', linestyle='none',
                       markerfacecolor=SUBJECT_COLORS[label],
                       markeredgecolor='k', markersize=9,
                       label=label[:2].capitalize()))
    shape_handles = [
        Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='0.6',
               markeredgecolor='k', markersize=9, label='position'),
        Line2D([0], [0], marker='s', linestyle='none', markerfacecolor='0.6',
               markeredgecolor='k', markersize=9, label='velocity'),
    ]
    size_vals = [0.25, 0.5, 0.75, 1.0]
    size_handles = [
        Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='0.7',
               markeredgecolor='k', markersize=np.sqrt(vaf_to_size(v)),
               label=f"{v:.2f}")
        for v in size_vals
    ]

    leg_subj = ax.legend(handles=subj_handles, title="Subject",
                         loc='upper left', fontsize=8, title_fontsize=9,
                         framealpha=0.9)
    leg_shape = ax.legend(handles=shape_handles, title="Target",
                          loc='upper right', fontsize=8, title_fontsize=9,
                          framealpha=0.9)
    ax.add_artist(leg_subj)
    ax.legend(handles=size_handles, title="CV VAF (size)", loc='lower right',
              fontsize=8, title_fontsize=9, framealpha=0.9,
              labelspacing=1.3, borderpad=1.0)
    ax.add_artist(leg_shape)

    plt.tight_layout()

    if save_pdf or save_png:
        pdf_path = Path(file_name) if save_dir is None \
            else Path(save_dir) / file_name
        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return fig


def plot_alpha_swarm_by_subject(records, signif_vaf=0.05, save_dir=None,
                                save_pdf=True, save_png=None,
                                file_name="alpha_swarm_by_subject",
                                boundaries=ALPHA_BOUNDARIES,
                                title=("Alpha by subject and target "
                                       "(significant fits)")):
    """Per-subject swarm plot of fitted alpha, split by position vs velocity.

    One subplot column per subject group: Arthur -> "Arm", Greyson -> "Wrist",
    and Pop & Tot together -> "Hand" (united into one column, each kept in its
    own colour with an added subject legend when both are present). Within each
    subplot two swarms of alpha are shown -- position (circles) on the left,
    velocity (squares) on the right -- coloured by subject (see
    ``SUBJECT_COLORS``). Each point carries a vertical whisker spanning the
    actual Q1..Q3 quartiles of that dataset's per-chunk alphas (``alpha_q1`` /
    ``alpha_q3``, i.e. the interquartile range), showing how variable the alpha
    estimate is across chunks. Points from the same dataset (same file, input
    and target axis) are connected across the two swarms by a thin black line.
    Horizontal dashed lines mark the alpha classification ("judgement")
    boundaries. The y-axis spans the alpha range [-1.5, 1.5].

    Only *significant* fits are shown: records whose median cross-validated VAF
    exceeds ``signif_vaf`` (and whose alpha / CV VAF are finite).

    ``records`` uses the same keys as ``plot_alpha_cvvaf_summary`` plus
    ``in_name`` (for pairing). Returns the Figure (or None).
    """
    from matplotlib.lines import Line2D

    recs = [r for r in records
            if np.isfinite(r.get("alpha", np.nan))
            and np.isfinite(r.get("cv_vaf", np.nan))
            and r.get("cv_vaf", -np.inf) > signif_vaf]
    if not recs:
        print("plot_alpha_swarm_by_subject: no significant records to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    # Subject-group columns: Arthur -> "Arm", Greyson -> "Wrist", and Pop & Tot
    # together -> "Hand" (united into one column, each kept in its own colour).
    # Any unexpected subject gets its own column, labelled by its name.
    group_defs = [("Arm", ["Arthur"]),
                  ("Wrist", ["Greyson", "Grayson"]),
                  ("Hand", ["Pop", "Tot"])]
    present = {r.get("subject", "") for r in recs} - {""}
    known = {s for _label, members in group_defs for s in members}
    groups = []          # (column label, [present subjects in this column])
    for label, members in group_defs:
        members_present = [s for s in members if s in present]
        if members_present:
            groups.append((label, members_present))
    for s in sorted(present - known):
        groups.append((s, [s]))
    if not groups:
        return None

    marker_by_motion = {"position": "o", "velocity": "s"}
    x_by_motion = {"position": 0.0, "velocity": 1.0}
    width = 0.26

    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n + 1.0, 5.5),
                             sharey=True, squeeze=False)
    axes = axes[0]

    for ax, (label, members) in zip(axes, groups):
        srecs = [r for r in recs if r.get("subject") in members]
        rng = np.random.default_rng(1)

        # Jittered x for every point, keyed by dataset for cross-swarm pairing;
        # the point's subject is kept so it can be coloured individually (Pop and
        # Tot share the "Hand" column but keep their own colours).
        coords = []          # (x, alpha, motion, key, alpha_q1, alpha_q3, subject)
        for motion in ("position", "velocity"):
            grp = [r for r in srecs if r.get("motion") == motion]
            jit = (rng.random(len(grp)) - 0.5) * 2.0 * width
            for r, dx in zip(grp, jit):
                key = (r.get("file_name", ""), r.get("in_name", ""),
                       _target_base(r.get("out_name", "")))
                q1 = r.get("alpha_q1", np.nan)
                q3 = r.get("alpha_q3", np.nan)
                q1 = float(q1) if q1 is not None else np.nan
                q3 = float(q3) if q3 is not None else np.nan
                coords.append((x_by_motion[motion] + dx, r["alpha"],
                               motion, key, q1, q3, r.get("subject", "")))

        # Light green shading of the pass-through region (between the first two
        # judgement boundaries, i.e. -0.5 <= alpha < 0.3).
        if len(boundaries) >= 2:
            ax.axhspan(boundaries[0], boundaries[1], facecolor='limegreen',
                       alpha=0.12, zorder=0)

        # Judgement boundaries.
        for b in boundaries:
            ax.axhline(b, color='0.5', linestyle='--', linewidth=1, zorder=1)

        # Connect the position and velocity point of each shared dataset.
        by_key = {}
        for x, a, motion, key, _q1, _q3, _subj in coords:
            by_key.setdefault(key, {})[motion] = (x, a)
        for d in by_key.values():
            if "position" in d and "velocity" in d:
                (xp, ap), (xv, av) = d["position"], d["velocity"]
                ax.plot([xp, xv], [ap, av], color='k', linewidth=0.5,
                        linestyle='--', zorder=2)

        # Swarm points, coloured by subject, each with a vertical whisker
        # spanning the actual Q1..Q3 of its per-chunk alphas (the IQR).
        cap = 0.04
        for x, a, motion, key, q1, q3, subj in coords:
            if np.isfinite(q1) and np.isfinite(q3):
                ax.vlines(x, q1, q3, color='0.3', linewidth=1.0,
                          alpha=0.7, zorder=2.5)
                ax.hlines([q1, q3], x - cap, x + cap, color='0.3',
                          linewidth=1.0, alpha=0.7, zorder=2.5)
            ax.scatter(x, a, s=80, color=SUBJECT_COLORS.get(subj, "0.5"),
                       marker="o",
                       edgecolor='k', linewidth=0.5, alpha=0.85, zorder=3)

        # Median of each motion group (pooled over the whole column).
        for motion in ("position", "velocity"):
            vals = [a for x, a, m, k, _q1, _q3, _subj in coords if m == motion]
            if vals:
                c = x_by_motion[motion]
                ax.hlines(float(np.median(vals)), c - width, c + width,
                          color='0.2', linewidth=2.5, zorder=4)

        ax.set_title(label, fontsize=11)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-1.5, 1.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["position", "velocity"])
        ax.grid(True, axis='y', alpha=0.15)

        # When a column holds more than one subject (Pop + Tot in "Hand"), add a
        # colour legend so the two subjects can be told apart. add_artist keeps it
        # even if the shared shape legend is later attached to the same axes.
        if len(members) > 1:
            subj_handles = [
                Line2D([0], [0], marker='o', linestyle='none',
                       markerfacecolor=SUBJECT_COLORS.get(s, "0.5"),
                       markeredgecolor='k', markersize=8,
                       label=s[:2].capitalize())
                for s in members]
            leg = ax.legend(handles=subj_handles, title="Subject",
                            loc='upper right', fontsize=7, title_fontsize=8,
                            framealpha=0.9)
            ax.add_artist(leg)

    axes[0].set_ylabel(r"Fractional order $\alpha$")

    # Region labels for the judgement bands, on the right of the last subplot.
    region_labels = [(-1.25, "integral"), (-0.1, "pass-through"),
                     (0.55, "partial deriv."), (1.25, "derivative")]
    for y, lab in region_labels:
        axes[-1].text(1.68, y, lab, fontsize=7.5, color='0.35',
                      va='center', ha='left', rotation=90, clip_on=False)

    # Shared shape legend (colour is redundant with the subject columns).
    shape_handles = [
        Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='0.6',
               markeredgecolor='k', markersize=8, label='position'),
        Line2D([0], [0], marker='s', linestyle='none', markerfacecolor='0.6',
               markeredgecolor='k', markersize=8, label='velocity'),
    ]
    axes[0].legend(handles=shape_handles, title="Target", loc='upper left',
                   fontsize=8, title_fontsize=9, framealpha=0.9)

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 0.97, 1))

    if save_pdf or save_png:
        pdf_path = Path(file_name) if save_dir is None \
            else Path(save_dir) / file_name
        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return fig


SPLIT_COLORS = {"pos": "#eb6834", "neg": "#1baf7a"}   # x' > 0 / x' < 0
SPLIT_MARKERS = {"pos": "o", "neg": "^"}
SPLIT_CONTROL_COLOR = "0.55"                          # shifted-mask control


def _lin_ccc(x, y):
    """Lin's concordance correlation coefficient: agreement of y with x around
    the identity line (1 = identical; penalises both scatter and offset)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return np.nan
    sxy = np.mean((x - x.mean()) * (y - y.mean()))
    den = x.var() + y.var() + (x.mean() - y.mean()) ** 2
    return float(2.0 * sxy / den) if den > 0 else np.nan


def _wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value of paired samples (NaN pairs
    dropped)."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(ok) < 3 or np.allclose(a[ok], b[ok]):
        return np.nan
    try:
        return float(wilcoxon(a[ok], b[ok]).pvalue)
    except Exception:
        return np.nan


def plot_split_alpha_summary(records, signif_vaf=0.05, save_dir=None,
                             save_pdf=True, save_png=None,
                             file_prefix="alpha_split"):
    """Pooled comparison of the x' > 0 / x' < 0 alphas with the all-samples
    alpha, one point per analysis (significant fits only, as in
    ``plot_alpha_swarm_by_subject``: all-samples median CV VAF > ``signif_vaf``).

    Each alpha is the median of the per-chunk alphas, from the same estimator
    as the reported all-samples alpha (see the split block of
    ``plot_IRF_segments``). Two figures, position and velocity targets side by
    side in each:

    ``<file_prefix>_vs_all``  x'>0 and x'<0 alpha against the all-samples alpha,
        with the identity line; each panel reports Lin's concordance (CCC) and
        the median |delta alpha| per condition.
    ``<file_prefix>_change``  delta alpha = split alpha - all-samples alpha, for
        the direction split and for the shifted-mask control (the same masks
        circularly shifted by half a chunk: same amount of data, unrelated to the
        movement direction). The Wilcoxon signed-rank p-value compares |delta
        alpha| of the two per analysis, i.e. whether the direction split moves
        alpha further from the all-samples value than fitting on an arbitrary
        subset of the same size does.

    ``records`` are the pooled summary records with a ``split_alpha`` dict
    (keys ``pos``, ``neg``, ``pos_shifted``, ``neg_shifted``). Returns the two
    Figures (or None when there is nothing to plot).
    """
    from matplotlib.lines import Line2D

    recs = [r for r in records
            if r.get("split_alpha")
            and np.isfinite(r.get("alpha", np.nan))
            and np.isfinite(r.get("cv_vaf", np.nan))
            and r.get("cv_vaf", -np.inf) > signif_vaf]
    if not recs:
        print("plot_split_alpha_summary: no significant records with split "
              "alphas to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    motions = [m for m in ("position", "velocity")
               if any(r.get("motion") == m for r in recs)]
    cond_label = {"pos": "x' > 0 (position increasing)",
                  "neg": "x' < 0 (position decreasing)"}

    def arrays(motion):
        rs = [r for r in recs if r.get("motion") == motion]
        a_all = np.array([r["alpha"] for r in rs], dtype=float)
        sa = {k: np.array([r["split_alpha"].get(k, np.nan) for r in rs],
                          dtype=float)
              for k in ("pos", "neg", "pos_shifted", "neg_shifted")}
        return a_all, sa

    lim = (-1.6, 1.6)
    figs = []

    # --- Figure 1: split alpha vs all-samples alpha --------------------------
    fig1, axes1 = plt.subplots(1, len(motions), figsize=(5.2 * len(motions), 5.4),
                               squeeze=False)
    axes1 = axes1[0]
    for ax, motion in zip(axes1, motions):
        a_all, sa = arrays(motion)
        ax.plot(lim, lim, color='0.35', linestyle='--', linewidth=1, zorder=1)
        ax.text(lim[1] - 0.05, lim[1] - 0.12, "same α", color='0.35',
                fontsize=8, ha='right', va='top', rotation=45,
                rotation_mode='anchor', transform=ax.transData)
        # Pair the two directions of each analysis with a thin vertical line.
        for x, yp, yn in zip(a_all, sa["pos"], sa["neg"]):
            if np.isfinite(x) and np.isfinite(yp) and np.isfinite(yn):
                ax.plot([x, x], [yp, yn], color='0.8', linewidth=1, zorder=2)
        lines = []
        for key in ("pos", "neg"):
            ax.scatter(a_all, sa[key], s=46, marker=SPLIT_MARKERS[key],
                       facecolor=SPLIT_COLORS[key], edgecolor='white',
                       linewidth=1.2, zorder=3, label=cond_label[key])
            d = sa[key] - a_all
            sym = ">" if key == "pos" else "<"
            lines.append(f"x' {sym} 0:  CCC = {_lin_ccc(a_all, sa[key]):.2f},  "
                         f"median |Δα| = {np.nanmedian(np.abs(d)):.2f}")
        n = int(np.count_nonzero(np.isfinite(a_all)))
        ax.text(0.03, 0.97, "\n".join(lines + [f"n = {n} analyses"]),
                transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9,
                          edgecolor='0.8'))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.set_title(f"EMG → {motion}")
        ax.set_xlabel(r"$\alpha$, all samples")
    axes1[0].set_ylabel(r"$\alpha$, x' > 0 or x' < 0 samples only")
    axes1[-1].legend(loc='lower right', fontsize=8.5, framealpha=0.9)
    fig1.suptitle(r"Fractional order $\alpha$ by movement direction vs all "
                  r"samples" + f"  (significant fits, CV VAF > {signif_vaf:g})")
    fig1.tight_layout()
    figs.append(fig1)

    # --- Figure 2: delta alpha, direction split vs shifted-mask control ------
    fig2, axes2 = plt.subplots(1, len(motions), figsize=(5.2 * len(motions), 5.0),
                               squeeze=False, sharey=True)
    axes2 = axes2[0]
    xpos = {("pos", False): 0.0, ("pos", True): 1.0,
            ("neg", False): 2.5, ("neg", True): 3.5}
    rng = np.random.default_rng(0)
    for ax, motion in zip(axes2, motions):
        a_all, sa = arrays(motion)
        ax.axhline(0.0, color='0.35', linewidth=1, zorder=1)
        top = []
        for key in ("pos", "neg"):
            d_dir = sa[key] - a_all
            d_sh = sa[f"{key}_shifted"] - a_all
            jit = rng.uniform(-0.12, 0.12, size=d_dir.size)
            x0, x1 = xpos[(key, False)], xpos[(key, True)]
            # Paired connectors (same analysis), behind the points.
            for j, (u, v) in enumerate(zip(d_dir, d_sh)):
                if np.isfinite(u) and np.isfinite(v):
                    ax.plot([x0 + jit[j], x1 + jit[j]], [u, v], color='0.88',
                            linewidth=0.8, zorder=2)
            for x, d, col in ((x0, d_dir, SPLIT_COLORS[key]),
                              (x1, d_sh, SPLIT_CONTROL_COLOR)):
                ax.scatter(x + jit, d, s=40, marker=SPLIT_MARKERS[key],
                           facecolor=col, edgecolor='white', linewidth=1.0,
                           zorder=3)
                q1, med, q3 = np.nanpercentile(d, [25, 50, 75])
                ax.add_patch(mpl.patches.Rectangle(
                    (x - 0.3, q1), 0.6, q3 - q1, facecolor='none',
                    edgecolor='0.2', linewidth=1, zorder=4))
                ax.plot([x - 0.3, x + 0.3], [med, med], color='0.1',
                        linewidth=2, zorder=4)
            # Paired test on |delta alpha|: is alpha further from the
            # all-samples value after the direction split than after the
            # shifted (direction-blind) split of the same size?
            top.append((x0, x1, np.nanmax(np.r_[d_dir, d_sh]),
                        _wilcoxon_p(np.abs(d_dir), np.abs(d_sh))))
        ymax = max(t[2] for t in top if np.isfinite(t[2]))
        for x0, x1, _, p in top:
            yb = ymax + 0.15
            ax.plot([x0, x0, x1, x1], [yb - 0.05, yb, yb, yb - 0.05],
                    color='0.2', linewidth=1)
            ax.text((x0 + x1) / 2, yb + 0.03, f"|Δα|: {_p_str(p)}",
                    ha='center', va='bottom', fontsize=8.5)
        ax.set_xticks([xpos[k] for k in (("pos", False), ("pos", True),
                                         ("neg", False), ("neg", True))])
        ax.set_xticklabels(["x' > 0", "shifted\ncontrol",
                            "x' < 0", "shifted\ncontrol"], fontsize=9)
        ax.set_xlim(-0.6, 4.1)
        ax.grid(True, axis='y', alpha=0.25, linewidth=0.6)
        ax.set_title(f"EMG → {motion}  (n = "
                     f"{int(np.count_nonzero(np.isfinite(a_all)))})")
    axes2[0].set_ylabel(r"$\Delta\alpha$ = $\alpha$(subset) − $\alpha$(all samples)")
    handles = [
        Line2D([0], [0], marker=SPLIT_MARKERS["pos"], linestyle='none',
               markerfacecolor=SPLIT_COLORS["pos"], markeredgecolor='white',
               markersize=8, label=cond_label["pos"]),
        Line2D([0], [0], marker=SPLIT_MARKERS["neg"], linestyle='none',
               markerfacecolor=SPLIT_COLORS["neg"], markeredgecolor='white',
               markersize=8, label=cond_label["neg"]),
        Line2D([0], [0], marker='o', linestyle='none',
               markerfacecolor=SPLIT_CONTROL_COLOR, markeredgecolor='white',
               markersize=8,
               label="shifted control (same masks shifted by half a chunk)"),
    ]
    fig2.legend(handles=handles, loc='lower center', ncol=3, fontsize=8.5,
                frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig2.suptitle(r"Change in $\alpha$ from the all-samples value: direction "
                  r"split vs shifted-mask control")
    fig2.tight_layout(rect=(0, 0.06, 1, 1))
    figs.append(fig2)

    if save_pdf or save_png:
        for fig, suffix in ((fig1, "vs_all"), (fig2, "change")):
            name = f"{file_prefix}_{suffix}"
            pdf_path = Path(name) if save_dir is None else Path(save_dir) / name
            _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return figs


def plot_alpha_r2_by_subject(records, save_dir=None, save_pdf=True,
                             save_png=None,
                             file_name="alpha_r2_by_subject_three",
                             r2_floor=-1.0,
                             title=("Three-alpha fit $R^2$ by subject and "
                                    "target")):
    """Three-alpha variant of the by-subject figure (used with --three_alpha).

    Grid layout: one column per subject, two rows (position on top, velocity on
    the bottom). Within each cell the three fixed-alpha models (alpha = -1
    integral, 0 pass-through, +1 derivative) form three x-groups, and the y-axis
    is each model's frequency-domain fit R^2, floored to ``r2_floor`` (default
    -1) at the bottom and capped at 1 at the top. Only models that pass the VAF
    significance threshold (their ``significant`` flag, i.e. td_vaf > signif_vaf
    from the fitting run) are plotted; the connecting lines and the per-group
    median/IQR use only those points. For every dataset the surviving models'
    points are connected by a thin dashed line (a slopegraph), showing which
    alpha best explains that dataset. Colour = subject; marker = circle
    (position) / square (velocity).

    Uses the ``alpha_models`` field of each record (a list of
    ``{alpha, freq_r2, ...}`` in THREE_ALPHA_MODELS order); records without it
    (i.e. runs not using three_alpha) are skipped. Returns the Figure (or None).
    """
    recs = [r for r in records if r.get("alpha_models")]
    if not recs:
        print("plot_alpha_r2_by_subject: no three-alpha records to plot.")
        return None

    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    order = ["Arthur", "Greyson", "Pop", "Tot"]
    present = {r.get("subject", "") for r in recs}
    subjects = [s for s in order if s in present]
    subjects += sorted(present - set(order) - {""})
    if not subjects:
        return None

    model_alphas = [a for (_n, a, _c) in THREE_ALPHA_MODELS]   # [-1, 0, 1]
    model_names = [nm for (nm, _a, _c) in THREE_ALPHA_MODELS]
    centers = list(range(len(THREE_ALPHA_MODELS)))             # 0, 1, 2
    motions = ["position", "velocity"]
    marker_by_motion = {"position": "o", "velocity": "s"}
    jit_width = 0.10     # horizontal spread of the dots within a group
    box_width = 0.26     # half-width of the median line and IQR box

    def clamp(v):
        if not np.isfinite(v):
            return np.nan
        return min(1.0, max(r2_floor, float(v)))

    n = len(subjects)
    fig, axes = plt.subplots(len(motions), n, figsize=(2.9 * n + 1.0, 7.8),
                             sharex=True, sharey=True, squeeze=False)

    for ci, subj in enumerate(subjects):
        color = SUBJECT_COLORS.get(subj, "0.5")
        for ri, motion in enumerate(motions):
            ax = axes[ri][ci]
            cell = [r for r in recs
                    if r.get("subject") == subj and r.get("motion") == motion]
            n_ds = len(cell)
            offsets = (np.linspace(-jit_width, jit_width, n_ds) if n_ds > 1
                       else np.array([0.0]))

            ax.axhline(0.0, color='0.6', linewidth=0.8, linestyle=':', zorder=1)

            # Median line and IQR box for each alpha group (across datasets),
            # over only the models that pass the VAF significance threshold.
            for gi, c in enumerate(centers):
                vals = [clamp(ds["alpha_models"][gi].get("freq_r2", np.nan))
                        for ds in cell
                        if gi < len(ds["alpha_models"])
                        and ds["alpha_models"][gi].get("significant")]
                vals = [v for v in vals if np.isfinite(v)]
                if not vals:
                    continue
                q1, q3 = np.percentile(vals, [25, 75])
                ax.fill_betweenx([q1, q3], c - box_width, c + box_width,
                                 facecolor=color, alpha=0.18, edgecolor=color,
                                 linewidth=1.0, zorder=1)
                ax.hlines(float(np.median(vals)), c - box_width, c + box_width,
                          color='k', linewidth=2.0, zorder=4)

            for ds, off in zip(cell, offsets):
                models = ds["alpha_models"]
                xs, ys = [], []
                for gi, m in enumerate(models[:len(centers)]):
                    # Only plot points that pass the VAF significance threshold.
                    if not m.get("significant"):
                        continue
                    y = clamp(m.get("freq_r2", np.nan))
                    if not np.isfinite(y):
                        continue
                    xs.append(centers[gi] + off)
                    ys.append(y)
                if len(xs) >= 2:      # connect this dataset across alpha groups
                    ax.plot(xs, ys, color='k', linewidth=0.5, linestyle='--',
                            zorder=2)
                for x, y in zip(xs, ys):
                    ax.scatter(x, y, s=40, color=color,
                               marker=marker_by_motion[motion],
                               edgecolor='k', linewidth=0.5, alpha=0.85,
                               zorder=3)

            ax.set_xlim(-0.6, centers[-1] + 0.6)
            ax.set_ylim(r2_floor, 1.0)
            ax.set_xticks(centers)
            ax.grid(True, axis='y', alpha=0.15)
            if ri == 0:
                ax.set_title(subj[:2].capitalize(), fontsize=11)
            if ri == len(motions) - 1:
                ax.set_xticklabels(
                    [rf"$\alpha$={a:+.0f}" + f"\n{nm}"
                     for a, nm in zip(model_alphas, model_names)], fontsize=8)
            if ci == 0:
                ax.set_ylabel(rf"Fit $R^2$ ({motion})")

    fig.suptitle(title)
    fig.tight_layout()

    if save_pdf or save_png:
        pdf_path = Path(file_name) if save_dir is None \
            else Path(save_dir) / file_name
        _save_fig(fig, pdf_path, save_pdf=save_pdf, save_png=save_png)

    plt.show()
    return fig


def plot_IRF(samp_rate, in_sig, out_sig, in_name, out_name, file_name):
    (IRF, VAF) = TD_impulse_response(in_sig, out_sig, 30)
    plot_sigs(
        samp_rate, 0, 0, IRF,
        labels=[f"{in_name} {out_name} (VAF = {VAF:.3g})"],
        title=f"{file_name} length = {int(len(in_sig)/samp_rate)} sec"
    )
    return IRF


def TD_impulse_response(u, y, n_keep, n_buffer=0, alpha=1e-3, window='hann',
                        detrend=False, smooth_lambda=0.0, vaf_mode='full',
                        normalize=False, ridge_relative=False,
                        samp_rate=30.0, irf_lpf=None, return_full=False,
                        row_mask=None):
    """
    Estimate a two-sided impulse response using ridge-regularized
    time-domain least squares, then taper and trim to reduce edge effects.

    Parameters
    ----------
    u : array_like
        Input signal.
    y : array_like
        Output signal, same length as u.
    n_keep : int or None
        Number of lags to keep on each side of zero in final output.
        Final h length = 2*n_keep + 1. If None, it is sized to the input length
        as ``(len(u) - 1) // 2`` (a basic_test-like full-length kernel) and
        ``n_buffer`` is forced to 0.
    n_buffer : int or None
        Extra lags on each side used during estimation.
        Total estimated half-width = n_keep + n_buffer.
        If None, defaults to n_keep.
    alpha : float
        Ridge regularization strength.
    window : {'hann', 'hamming', None}
        Optional taper applied before trimming. Ignored when ``smooth_lambda``
        is > 0 (the smoothness prior then provides the regularization).
    detrend : bool, optional
        (Fix 4) If True, linearly detrend u and y before estimation instead of
        only removing their means. Helps with slow drift in long recordings.
        Default False (mean removal only, original behavior).
    smooth_lambda : float, optional
        (Fix 3) If > 0, add a second-difference (Tikhonov) smoothness penalty
        ``smooth_lambda * ||D h||^2`` to the normal equations and skip the
        post-hoc ``window`` taper, so the estimate is smooth by construction.
        Default 0.0 (no smoothness prior; original post-hoc taper is used).
    vaf_mode : {'full', 'kept'}, optional
        (Fix 2) 'full' computes VAF from the full estimated (and tapered) IRF
        including the discarded buffer lags (original behavior). 'kept' computes
        VAF from only the trimmed IRF that is actually returned, so the score
        reflects the kernel you keep. Default 'full'.
    normalize : bool, optional
        (Fix 5) If True, z-score (unit-variance) the already mean-removed /
        detrended u and y before building the lag matrix and solving. This
        well-conditions the near-singular ridge solve and makes the
        regularization gain-independent; the returned kernel is rescaled back to
        physical (output-per-input) units, so VAF, plotting and the
        cross-validation path are unaffected. Default False.
    ridge_relative : bool, optional
        (Fix 6) If True, scale the ridge to the input power,
        ``alpha_eff = alpha * mean(diag(U.T@U))``, instead of using the fixed
        absolute ``alpha``. Keeps the effective regularization a consistent
        fraction of the signal energy regardless of the raw input units, so
        low-variance inputs (e.g. near-cancelling agonist-antagonist EMG
        differences) are no longer over-regularized. Default False.
    samp_rate : float, optional
        Sampling rate (Hz) of the signals, i.e. the rate at which the IRF kernel
        is sampled (each lag = 1/samp_rate s). Only used to set the cut-off of
        ``irf_lpf``. Default 30.0.
    irf_lpf : float or None, optional
        Zero-phase Butterworth low-pass cut-off (Hz), order 4, applied to the
        estimated IRF *kernel* (after tapering/smoothing, before trimming) to
        suppress high-frequency estimation noise in the kernel itself -- e.g. at
        the EMG low-pass cut-off (~10 Hz). This is distinct from filtering the
        input/output signals. Skipped when None or not below Nyquist.
        Default None.
    return_full : bool, optional
        If True, return the full estimated kernel (all ``n_keep + n_buffer`` lags
        on each side) instead of the trimmed +-``n_keep`` kernel. VAF is still
        computed per ``vaf_mode``. Lets callers score/reconstruct with every lag
        (e.g. cross-validation in ``vaf_mode='full'``) while still visualizing
        only the trimmed kernel. Default False.
    row_mask : array_like of bool or None, optional
        If given (same length as u), only the output samples y[t] with
        ``row_mask[t]`` True enter the least-squares fit and the VAF; the lagged
        inputs u[t-k] still come from the full continuous signal. This gives a
        conditional IRF for a subset of time points (e.g. periods where the
        position increases, see ``derivative_sign_masks``). Mean removal /
        detrending and ``normalize`` act on the whole signal; the selected rows
        are then additionally centred (an intercept for the subset) so a
        condition-dependent offset in y does not leak into the IRF. Default
        None (all samples, original behavior).

    Returns
    -------
    h : ndarray
        Impulse response: the trimmed +-n_keep kernel (length 2*n_keep + 1), or
        the full +-(n_keep+n_buffer) kernel when ``return_full=True``.
    vaf : float
        Variance accounted for. See ``vaf_mode``.
    lags : ndarray
        Integer lag values corresponding to h.
    """
    u = np.asarray(u).ravel()
    y = np.asarray(y).ravel()

    if len(u) != len(y):
        raise ValueError("u and y must have same length")

    # n_keep=None -> size the kernel to the chunk (like basic_test): a two-sided
    # half-width of (N-1)//2 gives ~N taps for N samples. No estimation buffer is
    # used in this mode, so nothing is trimmed and the returned kernel is the
    # full estimated one.
    if n_keep is None:
        n_keep = _auto_n_lags(len(u))
        n_buffer = 0

    if n_keep < 0:
        raise ValueError("n_keep must be nonnegative")
    if vaf_mode not in ('full', 'kept'):
        raise ValueError("vaf_mode must be 'full' or 'kept'")

    if n_buffer is None:
        n_buffer = n_keep

    n_lags = n_keep + n_buffer
    # print(f'N lags {n_lags} {n_keep} {n_buffer}')

    # (Fix 4) optional linear detrend, otherwise mean removal as before.
    if detrend:
        u = signal.detrend(u, type='linear')
        y = signal.detrend(y, type='linear')
    else:
        u = u - np.mean(u)
        y = y - np.mean(y)

    # (Fix 5) optional unit-variance normalization of the centered signals. The
    # kernel is rescaled back by (sy / su) just before returning, so the result
    # stays in physical output-per-input units.
    su = sy = 1.0
    if normalize:
        su = float(np.std(u)) or 1.0
        sy = float(np.std(y)) or 1.0
        u = u / su
        y = y / sy

    N = len(u)
    lags_full = np.arange(-n_lags, n_lags + 1)
    U = np.zeros((N, len(lags_full)))

    for j, lag in enumerate(lags_full):
        if lag < 0:
            U[:lag, j] = u[-lag:]
        elif lag > 0:
            U[lag:, j] = u[:-lag]
        else:
            U[:, j] = u

    # Optional row selection: fit (and score) only the chosen output samples.
    if row_mask is None:
        U_fit, y_fit = U, y
    else:
        rows = np.asarray(row_mask, dtype=bool).ravel()
        if len(rows) != N:
            raise ValueError("row_mask must have the same length as u")
        if not np.any(rows):
            raise ValueError("row_mask selects no samples")
        # Centre within the subset (= an unpenalised intercept for it): the
        # whole-signal mean removal above does not centre a subset, and y can
        # have a condition-dependent mean that the IRF would bend to absorb.
        U_fit = U[rows] - U[rows].mean(axis=0)
        y_fit = y[rows] - y[rows].mean()

    p = U.shape[1]
    A0 = U_fit.T @ U_fit
    # (Fix 6) scale the ridge to the input power so the effective regularization
    # is a gain-independent fraction, not the fixed absolute value.
    alpha_eff = alpha * (np.trace(A0) / p) if ridge_relative else alpha
    A = A0 + alpha_eff * np.eye(p)

    # (Fix 3) optional second-difference smoothness prior.
    if smooth_lambda > 0:
        D = np.diff(np.eye(p), n=2, axis=0)   # (p-2, p) second-difference op
        A = A + smooth_lambda * (D.T @ D)

    b = U_fit.T @ y_fit
    h_full = np.linalg.solve(A, b)

    # Post-hoc taper only when no smoothness prior is used.
    if smooth_lambda == 0:
        if window == 'hann':
            h_full = h_full * np.hanning(len(h_full))
        elif window == 'hamming':
            h_full = h_full * np.hamming(len(h_full))
        elif window is not None:
            raise ValueError("window must be 'hann', 'hamming', or None")

    # Low-pass filter the estimated IRF kernel itself (e.g. at the EMG low-pass
    # cut-off) to remove high-frequency estimation noise from the kernel. Applied
    # to the full kernel before trimming; VAF below is scored on the filtered
    # kernel (matching the returned IRF).
    if irf_lpf is not None and irf_lpf > 0 and irf_lpf < samp_rate / 2.0:
        h_full = lpf(h_full, irf_lpf, samp_rate, 4)

    center = len(h_full) // 2
    start = center - n_keep
    stop = center + n_keep + 1

    h = h_full[start:stop]
    lags = lags_full[start:stop]

    # (Fix 2) score either the full estimated IRF or only the kept kernel.
    if vaf_mode == 'kept':
        y_hat = U_fit[:, start:stop] @ h
    else:
        y_hat = U_fit @ h_full

    resid = y_fit - y_hat
    y_var = np.var(y_fit)
    vaf = np.nan if y_var == 0 else 1 - np.var(resid) / y_var

    # Optionally return the full estimated kernel (all n_keep + n_buffer lags)
    # instead of the trimmed +-n_keep one. Callers use this to score/reconstruct
    # with every lag (e.g. cross-validation in vaf_mode='full') while still
    # visualizing only the trimmed kernel.
    if return_full:
        h = h_full

    # (Fix 5) rescale the kernel back to physical output-per-input units. VAF was
    # computed in the normalized solve space and is scale-invariant, so it is
    # unchanged. No-op unless normalize=True.
    if normalize:
        h = h * (sy / su)

    return h, vaf  #, lags


def FD_impulse_response(x, y, n_lags, dt=1.0, l2_reg=0.0):
    """
    Estimate a two-sided impulse response h from input x and output y,
    assuming y = x * h for a linear time-invariant discrete system.

    Parameters
    ----------
    x : array_like
        Input signal.
    y : array_like
        Output signal, same length as x.
    n_lags : int
        Number of lags to retain on each side of zero.
        Returned h has length 2*n_lags + 1.
    dt : float, optional
        Sample interval. Included for convenience; not used directly here.
    l2_reg : float, optional
        Nonnegative regularization term for frequency-domain deconvolution.

    Returns
    -------
    h : ndarray
        Estimated two-sided impulse response of length 2*n_lags + 1.
    vaf : float
        Variance accounted for by the reconstructed output.
    """
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    if len(x) != len(y):
        raise ValueError("x and y must have the same length")

    if n_lags < 0:
        raise ValueError("n_lags must be nonnegative")

    n = 1 << int(np.ceil(np.log2(len(x) + len(y) - 1)))

    X = np.fft.fft(x, n=n)
    Y = np.fft.fft(y, n=n)

    denom = np.abs(X) ** 2 + l2_reg
    H = Y * np.conj(X) / denom

    h_full = np.real(np.fft.ifft(H))
    h_full = np.fft.fftshift(h_full)

    n_pts = len(h_full)
    center = n_pts // 2
    start = center - n_lags
    stop = center + n_lags + 1
    h = h_full[start:stop]

    y_hat = np.convolve(x, h, mode='same')
    resid = y - y_hat

    y_var = np.var(y)
    if y_var == 0:
        vaf = np.nan
    else:
        vaf = 1 - np.var(resid) / y_var

    return h, vaf


def plot_xy(samp_rate, min_t, max_t, x, y, label_x, label_y, title=None):
    # Need to add axis labels
    if max_t == 0:
        num_points = len(x)
        max_t = num_points / samp_rate
    else:
        num_points = (max_t-min_t)*samp_rate

    min_p = min_t * samp_rate
    max_p = min_p + num_points
    plt.figure(figsize=(10, 10))
    plt.plot(x[min_p:max_p], y[min_p:max_p])
    plt.xlabel(label_x)
    plt.ylabel(label_y)
    if title is not None:
        plt.title(title)
    plt.show()


def plot_sigs(samp_rate, min_t, max_t, *args, labels=None, title=None,save_pdf=True,
              save_dir=None):
    # Make saved graph text selectable and editable in the PDF viewer rather than drawn vector shapes
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = ['Arial']
    mpl.rcParams['pdf.fonttype'] = 42
    mpl.rcParams['ps.fonttype'] = 42

    n_sigs = len(args)
    if max_t == 0:
        num_points = len(args[0])
        max_t = num_points / samp_rate
    else:
        num_points = (max_t-min_t)*samp_rate
    num_points = int(num_points)
    time_axis = np.linspace(min_t, max_t, num_points)
    min_p = int(min_t * samp_rate)
    max_p = min_p + num_points

    fig_height = 2 * n_sigs + 2
    plt.figure(figsize=(10, fig_height))

    for i, arg in enumerate(args):
        if labels is not None:
            plt.plot(time_axis, arg[min_p:max_p], label=labels[i])
        else:
            plt.plot(time_axis, arg[min_p:max_p])

    plt.xlabel('Time (seconds)')

    pdf_name = "figure"
    if title is not None:
        pdf_name = str(title)[:16]
        plt.title(title)

    if labels is not None:
        label_str = "_".join(str(x) for x in labels)[:16]
        pdf_name += "_" + label_str
        plt.legend()

    pdf_name = pdf_name.replace(" ", "_").replace("/", "-")

    if save_pdf:
        if save_dir is None:
            pdf_path = Path(pdf_name).with_suffix(".pdf")
        else:
            pdf_path = (Path(save_dir) / pdf_name).with_suffix(".pdf")

        _save_fig(plt.gcf(), pdf_path, save_pdf=save_pdf)


def select_folder():
    # Initialize the Tkinter root window
    root = tk.Tk()
    root.withdraw()  # Hide the root window

    # Open a file dialog to select a folder
    folder_path = filedialog.askdirectory()
    return folder_path


def make_sine(freq, phase, length, samp_rate):
    # Generate x values
    x = np.linspace(0, length, length * samp_rate)

    # Calculate sine wave
    y = np.sin(x*freq*2*np.pi)
    return y


def make_noise(length, samp_rate):
    # length in seconds
    # call: x, y = make_noise(length, samp_rate)
    n = int(length * samp_rate)

    # Calculate noise
    noise = np.random.randn(n)
    return noise


def ccf(x, y, samp_rate):
    """Calculates the normalized cross-correlation between two signals."""

    x = (x - np.mean(x)) / (np.std(x) * len(x))
    y = (y - np.mean(y)) / (np.std(y))

    corr = signal.correlate(x, y, mode='same')
    lags = signal.correlation_lags(len(x), len(y), mode='same')/samp_rate
# Plotting the results
    plt.figure(figsize=(10, 5))
    plt.plot(lags, corr)
    #plt.plot(lags[-1000:1000], correlation[-1000:1000])
    plt.title('Cross-Correlation')
    plt.xlabel('Lag (sec)')
    plt.ylabel('Correlation Coefficient')
    plt.grid()
    plt.show()
    return


def tfc(sig1, sig2, samp_rate):
    f, Cxy = signal.coherence(sig1, sig2, samp_rate,nperseg=len(sig1)/50)
    plt.figure(figsize=(10, 6))
    plt.semilogx(f, Cxy)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Magnitude-squared coherence')
    plt.title('Magnitude-Squared Coherence')
    plt.show()
    return


def lpf(data, cutoff, fs, order):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    y = signal.filtfilt(b, a, data)
    return y


def causal_lpf(data, cutoff, fs, order=4):
    """Causal (one-directional) Butterworth low-pass filter.

    Unlike ``lpf`` (which uses zero-phase ``filtfilt`` and therefore mixes in
    future samples), this filters the signal forward only with ``lfilter`` so
    the output at time t depends solely on present and past samples -- i.e. it
    stays causal, at the cost of the usual filter phase lag.
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    return signal.lfilter(b, a, data)


def psd(sig,samp_rate, seg_len):
    frequencies, power_spectrum = welch(sig, samp_rate,  nperseg=seg_len)
    plt.figure(figsize=(10, 6))
    plt.loglog(frequencies, power_spectrum)
#    plt.title('Power Spectrum')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power')
    plt.show()
    return ()


def save_CSV(sig):
    root = tk.Tk()
    root.withdraw()  # hide main window

# Ask user for a filename
    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )

    if file_path:
        np.savetxt(file_path, sig, delimiter=",")


def PCA(X, n_components=None):
    # X: (n_samples, n_features)
    X = np.asarray(X)
    n_samples, n_features = X.shape

    if n_components is None:
        n_components = min(n_samples, n_features)

    # 1. Center data
    X_centered = X - X.mean(axis=0, keepdims=True)

    # 2. Covariance matrix (features x features)
    cov = np.cov(X_centered, rowvar=False)

    # 3. Eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(cov)

    # 4. Sort by decreasing eigenvalue
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # 5. Select first n_components eigenvectors (principal components)
    components = eigvecs[:, :n_components].T  # shape: (n_components, n_features)

    # 6. Project data onto principal components (optional)
    X_proj = X_centered @ components.T        # shape: (n_samples, n_components)

    return components, X_proj
