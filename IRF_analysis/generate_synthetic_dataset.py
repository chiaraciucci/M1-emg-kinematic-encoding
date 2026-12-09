#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate an artificial input/output dataset for testing the IRF / fractional
transfer-function analysis in this repository.

The input signal is white noise. The output signal is a weighted combination of
three transforms of that input -- its integral, a pure pass-through, and its
differential -- with a single fixed delay applied to the whole combination:

    output(t) = [ w_i * INTEGRAL(input)
                + w_p * input
                + w_d * DIFFERENTIAL(input) ]  evaluated at time (t - delay)
                + measurement noise

Because integral-of-white-noise (a random walk) and differential-of-white-noise
have wildly different amplitudes, each of the three components is normalised to
zero mean / unit variance BEFORE mixing, so the weights behave like genuine
proportions of the output's structure (disable with --no-normalize to mix the
raw transforms instead).

Expected recovery by the fractional model (see my_signals_toolbox.py): a pure
integral term is integral-like (alpha ~ -1), pass-through is ~0, and a pure
differential term is derivative-like (alpha ~ +1). A mix lands in between, so
this script is a ground-truth generator for validating the alpha classification.

Examples
--------
Equal thirds of integral / pass-through / differential, 0.1 s delay:
    python generate_synthetic_dataset.py -o synth_equal.csv \
        --integral 1 --passthrough 1 --differential 1 --delay 0.1

A mostly-derivative signal:
    python generate_synthetic_dataset.py -o synth_deriv.csv \
        --integral 0 --passthrough 0.2 --differential 0.8

Generate and immediately analyse it with the repo's IRF pipeline:
    python generate_synthetic_dataset.py -o synth.csv --analyze
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import my_signals_toolbox as st


def _normalize(sig):
    """Zero-mean, unit-variance a signal (no-op if it is constant)."""
    sig = np.asarray(sig, dtype=float)
    sig = sig - np.mean(sig)
    std = np.std(sig)
    return sig / std if std > 0 else sig


def _apply_delay(sig, delay_samples):
    """Causally delay a signal by an integer number of samples (zero-filled)."""
    if delay_samples <= 0:
        return np.asarray(sig, dtype=float)
    delayed = np.zeros_like(sig, dtype=float)
    delayed[delay_samples:] = sig[:-delay_samples]
    return delayed


def generate(duration, samp_rate, w_integral, w_passthrough, w_differential,
             delay_sec, noise_frac, seed, normalize=True):
    """Build (time, input, output) arrays for the synthetic dataset.

    Returns
    -------
    t : ndarray            time axis in seconds
    x : ndarray            white-noise input
    y : ndarray            combined, delayed, noisy output
    info : dict            the proportions/delay actually used (for reporting)
    """
    dt = 1.0 / samp_rate

    # White-noise input (reuse the toolbox generator for consistency).
    np.random.seed(seed)
    x = st.make_noise(int(round(duration)), samp_rate)
    n = len(x)
    t = np.arange(n) * dt

    # The three transforms of the input, in the same idioms the analysis uses
    # (np.gradient for a derivative, np.cumsum for an integral).
    # comp_integral = dt * np.cumsum(x)          # integral-like  -> alpha < 0
    comp_integral = np.zeros(n)  # leaky integrator
    tau = 2.0
    alpha = np.exp(-dt / tau)
    for i in range(1, n):
        comp_integral[i] = alpha * comp_integral[i-1] + tau * (1 - alpha) * x[i]

    comp_passthrough = x.astype(float).copy()  # pass-through    -> alpha ~ 0
    comp_differential = np.gradient(x, 1)     # derivative-like -> alpha > 0

    if normalize:
        comp_integral = _normalize(comp_integral)
        comp_passthrough = _normalize(comp_passthrough)
        comp_differential = _normalize(comp_differential)

    # Normalise the three weights so they act as proportions summing to 1.
    weights = np.array([w_integral, w_passthrough, w_differential], dtype=float)
    wsum = np.sum(np.abs(weights))
    if wsum == 0:
        raise ValueError("At least one of the three weights must be non-zero.")
    props = weights / wsum

    combo = (props[0] * comp_integral
             + props[1] * comp_passthrough
             + props[2] * comp_differential)

    # Apply the single fixed delay to the whole combination (output lags input).
    delay_samples = int(round(delay_sec * samp_rate))
    y = _apply_delay(combo, delay_samples)

    # Optional additive measurement noise, scaled to a fraction of output std.
    if noise_frac > 0:
        y = y + noise_frac * np.std(y) * np.random.uniform(-1, 1, size=n)

    info = {
        "n_samples": n,
        "dt": dt,
        "proportions": {
            "integral": float(props[0]),
            "passthrough": float(props[1]),
            "differential": float(props[2]),
        },
        "delay_sec": delay_samples * dt,
        "delay_samples": delay_samples,
    }
    return t, x, y, info


def _n_lags_cli(value):
    """Parse --n-lags: an integer, or 'auto'/'none' for a chunk-sized kernel
    (passes n_lags=None to the toolbox, which sizes it to the segment length)."""
    if value.strip().lower() in ("auto", "none"):
        return None
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Generate an artificial white-noise input / mixed-dynamics output "
            "CSV for testing the IRF and fractional transfer-function analysis."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-o", "--output", default="synthetic_dataset.csv",
        help="Output CSV filename.",
    )
    parser.add_argument(
        "--integral", type=float, default=0.0,
        help="Proportion (weight) of the INPUT INTEGRAL in the output.",
    )
    parser.add_argument(
        "--passthrough", type=float, default=0.0,
        help="Proportion (weight) of the pure PASS-THROUGH of the input.",
    )
    parser.add_argument(
        "--differential", type=float, default=0.0,
        help="Proportion (weight) of the INPUT DIFFERENTIAL in the output.",
    )
    parser.add_argument(
        "--delay", type=float, default=0.1,
        help="Fixed delay of the output relative to the input, in seconds.",
    )
    parser.add_argument(
        "--duration", type=float, default=600.0,
        help="Length of the recording in seconds.",
    )
    parser.add_argument(
        "--samp-rate", dest="samp_rate", type=float, default=30.0,
        help="Sampling rate in Hz (30 Hz matches the analysis pipeline).",
    )
    parser.add_argument(
        "--noise", dest="noise", type=float, default=1.0,
        help="Additive output measurement noise as a fraction of output std "
             "(0 = clean).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for the white-noise input (reproducibility).",
    )
    parser.add_argument(
        "--no-normalize", dest="normalize", action="store_false",
        help="Mix the raw transforms instead of unit-variance-normalising each "
             "component first (weights then act on raw amplitudes).",
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Show a plot of the input and output signals.",
    )
    parser.add_argument(
        "--analyze", action="store_true",
        help="After saving, run the repo's IRF/fractional analysis on the "
             "generated input/output to verify the recovered dynamics.",
    )
    parser.add_argument(
        "--three-alpha", dest="three_alpha", action="store_true",
        help="With --analyze, use the alternative three-model fit (alpha fixed "
             "at -1/0/+1) instead of the single free-alpha model.",
    )
    parser.add_argument(
        "--irf-normalize", dest="irf_normalize", action="store_true",
        default=True,  # THIS PARAMETER CHANGED DEFAULT
        help="With --analyze, z-score the input/output inside the IRF estimator "
             "(kernel rescaled to physical units). Distinct from --no-normalize, "
             "which controls the synthetic data generation.",
    )
    parser.add_argument(
        "--irf-relative-ridge", dest="irf_relative_ridge", action="store_true",
        default=True,  # THIS PARAMETER CHANGED DEFAULT
        help="With --analyze, scale the IRF ridge regularization to the input "
             "power instead of the fixed absolute value.",
    )
    parser.add_argument(
        "--n-lags", dest="n_lags", type=_n_lags_cli, default=30,
        help="Number of IRF lags per side used by the analysis, the "
             "reconstruction and the basic_test reference (int), or 'auto' to "
             "size it to the chunk/segment length (n_lags=None). Default: 2000.",
    )
    parser.add_argument(
        "--n-buffer", dest="n_buffer", type=_n_lags_cli, default=None,
        help="Extra IRF estimation lags per side, trimmed off before the kept "
             "kernel (int), or 'auto' for the toolbox default (0 when n_lags is "
             "'auto', else 120). Default: auto.",
    )
    parser.add_argument(
        "--alpha-span-power", dest="alpha_span_power", type=float, default=1.0,
        help="Exponent on the log-frequency span in the power-law alpha score "
             "J = RMSE / span**p. >1 relaxes the linearity requirement (favours "
             "wider windows). Default: 1.0.",
    )
    args = parser.parse_args(argv)

    t, x, y, info = generate(
        duration=args.duration,
        samp_rate=args.samp_rate,
        w_integral=args.integral,
        w_passthrough=args.passthrough,
        w_differential=args.differential,
        delay_sec=args.delay,
        noise_frac=args.noise,
        seed=args.seed,
        normalize=args.normalize,
    )

    df = pd.DataFrame({"time": t, "input": x, "output": y})
    out_path = Path(args.output)
    df.to_csv(out_path, index=False)

    p = info["proportions"]
    print(f"Saved synthetic dataset: {out_path.resolve()}")
    print(f"  samples           : {info['n_samples']} "
          f"({args.duration:.0f}s @ {args.samp_rate:.0f} Hz)")
    print(f"  proportions       : integral={p['integral']:.3f}, "
          f"pass-through={p['passthrough']:.3f}, "
          f"differential={p['differential']:.3f}")
    print(f"  fixed delay       : {info['delay_sec']:.4f} s "
          f"({info['delay_samples']} samples)")
    print(f"  output noise      : {args.noise:.3f} x output std")
    print(f"  component scaling : "
          f"{'unit-variance normalised' if args.normalize else 'raw'}")

    # Cross-validated VAF is computed by the --analyze pass; keep the same
    # choice for the --plot reconstruction so both refer to the same score.
    cv_vaf = True
    n_lags = args.n_lags
    n_buffer = args.n_buffer

    # Run the analysis first (when requested) so the --plot overlay can reuse the
    # reconstruction it already computes rather than re-estimating the IRF.
    recon = None
    if args.analyze:
        print("\nRunning IRF / fractional analysis on the generated signals...")
        _, _, _, _, fits = st.plot_IRF_segments(
            args.samp_rate, x, y, "input", "output",
            out_path.name, n_lags=n_lags, n_buffer=n_buffer, seg_sec=120,
            overlap=0.0,
            save_pdf=False,
            detrend=False, smooth_lambda=0.0,
            vaf_mode='full', cv_vaf=cv_vaf, signif_vaf=0.05,
            three_alpha=args.three_alpha,
            normalize=args.irf_normalize,
            ridge_relative=args.irf_relative_ridge,
            alpha_span_power=args.alpha_span_power,
        )
        recon = fits["recon_cv"] if cv_vaf else fits["recon"]
        if recon is None:            # cv requested but too few segments to fold
            recon = fits["recon"]

    if args.plot:
        # Overlay the output the IRF reconstructs -- the same signal whose VAF
        # (or CV VAF when cv_vaf is on) the analysis reports. Reuse the analysis
        # reconstruction when available, otherwise estimate it standalone with
        # matching options.
        if recon is None:
            recon = st.reconstruct_output_from_irf(
                args.samp_rate, x, y, n_lags=n_lags, n_buffer=n_buffer,
                seg_sec=120, overlap=0.0,
                cv=cv_vaf, vaf_mode='full',
                normalize=args.irf_normalize,
                ridge_relative=args.irf_relative_ridge,
            )
        recon_label = ("output reconstruction (CV VAF)" if cv_vaf
                       else "output reconstruction (VAF)")

        y_hat_est = basic_test(x, y, n_lags=n_lags)

        st.plot_sigs(args.samp_rate, 0, 0, x, y, recon, y_hat_est,
                     labels=["input (white noise)", "output (mixed dynamics)",
                             recon_label, 'basic_recon'],
                     title=out_path.stem, save_pdf=False)

    if args.plot or args.analyze:
        import matplotlib.pyplot as plt
        plt.show()


def basic_test(x, y, n_lags=None):
    """Minimal causal least-squares IRF fit used as a reference for the toolbox.

    By default this is a plain, unregularized, uncentered, full-length *causal*
    deconvolution: ``h = lstsq(X, y)`` with ``X`` the lower-triangular
    convolution matrix of ``x`` (``X[i,j] = x[i-j]`` for ``i >= j``). Each
    constant below switches ON one of the extra steps the toolbox's
    ``TD_impulse_response`` performs, so they can be added one at a time to see
    their effect. All are OFF by default, reproducing the raw reference fit.
    """
    from scipy import signal as _sig

    # --- toolbox-step toggles (all OFF by default = raw causal lstsq) ---------
    CENTER         = True   # subtract the mean of x and y before fitting
    DETREND        = True   # linearly detrend instead of mean removal
    NORMALIZE      = True   # z-score x and y, rescale the kernel back afterwards
    TWO_SIDED      = True   # two-sided lags (-N_LAGS..+N_LAGS) instead of causal
    N_LAGS         = n_lags    # limit kernel to this many lags (None = full length)
    RIDGE_ALPHA    = 0     # ridge strength (toolbox uses 1e-3); 0 = plain lstsq
    RIDGE_RELATIVE = True   # scale ridge to input power (alpha * mean(diag(XtX)))
    WINDOW         = 'hann'    # taper the kernel: 'hann', 'hamming', or None
    SAMP_RATE      = 30.0    # only used by IRF_LPF
    IRF_LPF        = None    # low-pass the kernel at this Hz (uses SAMP_RATE)
    # --------------------------------------------------------------------------

    u = np.asarray(x, dtype=float).ravel()
    y_orig = np.asarray(y, dtype=float).ravel()
    y = y_orig.copy()

    # Centering / detrend (the toolbox removes the mean by default).
    if DETREND:
        u = _sig.detrend(u, type='linear')
        y = _sig.detrend(y, type='linear')
    elif CENTER:
        u = u - np.mean(u)
        y = y - np.mean(y)

    # Optional unit-variance normalization (kernel rescaled back at the end).
    su = sy = 1.0
    if NORMALIZE:
        su = float(np.std(u)) or 1.0
        sy = float(np.std(y)) or 1.0
        u = u / su
        y = y / sy

    # Build the lag/design matrix. Causal full-length by default (X[i,j] = u[i-j]
    # for i >= j, else 0), which reproduces the original toeplitz construction.
    N = len(u)
    max_lag = (N - 1) if N_LAGS is None else int(N_LAGS)
    lags = (np.arange(-max_lag, max_lag + 1) if TWO_SIDED
            else np.arange(0, max_lag + 1))
    X = np.zeros((N, len(lags)))
    print(f'Number of lags: {len(lags)}')
    for j, lag in enumerate(lags):
        if lag < 0:
            X[:lag, j] = u[-lag:]
        elif lag > 0:
            X[lag:, j] = u[:-lag]
        else:
            X[:, j] = u

    # Solve: ridge normal equations if regularized, otherwise plain lstsq.
    if RIDGE_ALPHA > 0:
        A = X.T @ X
        alpha_eff = (RIDGE_ALPHA * (np.trace(A) / A.shape[0])
                     if RIDGE_RELATIVE else RIDGE_ALPHA)
        h_est = np.linalg.solve(A + alpha_eff * np.eye(A.shape[0]), X.T @ y)
    else:
        h_est, *_ = np.linalg.lstsq(X, y, rcond=None)

    # Optional kernel taper.
    if WINDOW == 'hann':
        h_est = h_est * np.hanning(len(h_est))
    elif WINDOW == 'hamming':
        h_est = h_est * np.hamming(len(h_est))
    elif WINDOW is not None:
        raise ValueError("WINDOW must be 'hann', 'hamming', or None")

    # Optional low-pass of the kernel itself.
    if IRF_LPF is not None and IRF_LPF > 0:
        h_est = st.lpf(h_est, IRF_LPF, SAMP_RATE, 4)

    # Reconstruct the output, undoing normalization / re-adding the removed
    # baseline so y_hat is comparable with the original y.
    y_hat_est = X @ h_est
    if NORMALIZE:
        y_hat_est = y_hat_est * sy
    if DETREND:
        y_hat_est = y_hat_est + (y_orig - _sig.detrend(y_orig, type='linear'))
    elif CENTER:
        y_hat_est = y_hat_est + np.mean(y_orig)

    vaf_est = 1 - np.var(y_orig - y_hat_est) / np.var(y_orig)
    print("basic test VAF est:", vaf_est)
    print("basic test Max abs error est:", np.max(np.abs(y_orig - y_hat_est)))

    return y_hat_est


if __name__ == "__main__":
    main()
