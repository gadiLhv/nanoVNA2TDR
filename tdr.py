"""TDR transform: complex S11(f) -> range-domain envelope.

Adapted from ``snp2tdr.m`` (reflection / S11 in place of the script's S21).

Pipeline per sweep:
  1. (optional) chirp filter: multiply by |H|^2, |H|^2 interpolated onto the
     live frequency grid.
  2. Place each measured point at bin round(f / df) of a positive-frequency
     grid 0..f_pad_max (step df). Bins below the sweep start stay zero -- this
     is the high-pass region and the generalization of the m-script's
     "lay the data from the DC bin" assumption to a sweep that starts above DC.
  3. Hermitian-extend to a two-sided spectrum, inverse-FFT, take the real part,
     and form the analytic envelope via the Hilbert transform.
  4. Map sample time to round-trip range:  range = c0 * t / 2.

The time-offset term (line 25 of the m-script) is intentionally omitted.
True resampling of the measured S11 onto an exact uniform grid is left as a
hook (see ``_NOTE`` below); for equally-spaced sweeps the nearest-bin placement
is exact apart from a sub-df shift of the sweep start.
"""

import os

import numpy as np
from scipy.signal import hilbert

C0 = 299_792_458.0  # speed of light in vacuum, m/s

_CHIRP_PATH = os.path.join(os.path.dirname(__file__), "chirp_filt.npz")

# _NOTE: interpolation hook -- to resample S11 onto a perfectly uniform
# 0..f_pad_max grid before the IFFT, replace the nearest-bin placement in
# compute_tdr() with an interp of real/imag (or mag/unwrapped-phase) parts.


def load_chirp_filter(path=_CHIRP_PATH):
    """Load the chirp-filter table.

    Returns:
        (f_hz, H) as float arrays, or (None, None) if the file is missing.
    """
    try:
        d = np.load(path)
        return d["f_mhz"].astype(float) * 1e6, np.asarray(d["H"], dtype=float)
    except Exception:
        return None, None


def padding_freq_for_resolution(dx_m, roundtrip=True):
    """Padding (max) frequency giving a range-axis sample spacing of ``dx_m``.

    dt = 1 / (2 * f_pad); range-axis spacing = c0 * dt / k, with k = 2 for the
    round-trip range axis (k = 1 for one-way path length):
        round-trip: dx = c0 / (4 * f_pad)  ->  f_pad = c0 / (4 * dx)
        one-way:    dx = c0 / (2 * f_pad)  ->  f_pad = c0 / (2 * dx)
    """
    k = 4.0 if roundtrip else 2.0
    return C0 / (k * dx_m)


def compute_tdr(freqs_hz, s11, f_pad_max_hz, *, roundtrip=True,
                use_chirp=False, chirp_f_hz=None, chirp_H=None):
    """Transform one sweep of complex S11 into a range-domain envelope.

    Args:
        freqs_hz: measured frequencies (Hz), equally spaced.
        s11: complex reflection coefficient at those frequencies.
        f_pad_max_hz: top of the zero-padded spectrum (sets sample spacing).
        roundtrip: if True the range axis is c0*t/2 (reflector distance),
            otherwise c0*t (one-way path length).
        use_chirp / chirp_f_hz / chirp_H: optional |H|^2 weighting.

    Returns:
        (range_m, envelope) arrays. Empty arrays if the input is degenerate.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    s = np.asarray(s11, dtype=complex)
    if freqs.size < 2:
        return np.empty(0), np.empty(0)
    df = float(freqs[1] - freqs[0])
    if df <= 0:
        return np.empty(0), np.empty(0)

    # 1. optional chirp filter (|H|^2) on the live grid; zero outside its band
    if use_chirp and chirp_H is not None and chirp_f_hz is not None:
        h2 = np.interp(freqs, chirp_f_hz, np.abs(chirp_H) ** 2,
                       left=0.0, right=0.0)
        s = s * h2

    # 2. positive-frequency grid 0..top (step df); cover the sweep regardless
    top = max(float(f_pad_max_hz), float(freqs[-1]))
    n_pos = int(np.floor(top / df)) + 1
    pos = np.zeros(n_pos, dtype=complex)
    idx = np.rint(freqs / df).astype(int)            # nearest bin
    keep = (idx >= 0) & (idx < n_pos)
    pos[idx[keep]] = s[keep]

    # 3. Hermitian two-sided spectrum (negative freqs first, as in snp2tdr.m)
    full = np.concatenate([np.conj(pos[1:][::-1]), pos])
    n = full.size
    tdr = np.fft.ifft(full) * np.sqrt(n / (2.0 * np.pi))
    env = np.abs(hilbert(np.real(tdr)))

    # 4. time -> range. f_top is the actual last positive bin (matches the
    #    m-script's fs = f_pad(end)*2).
    f_top = (n_pos - 1) * df
    dt = 1.0 / (2.0 * f_top)
    rng = C0 * np.arange(env.size) * dt
    if roundtrip:
        rng = rng / 2.0
    return rng, env
