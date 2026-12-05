# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: deconvolution.py
# Program: surfQuake & ISP
# Purpose: Receiver-function deconvolutions (water level and iterative time domain)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# The iterative deconvolution is adapted from the rf package
# (https://github.com/trichter/rf, rf/deconvolve.py), Copyright 2013-2019 Tom Eulenfeld, MIT license.
# --------------------------------------------------------------------

"""
Receiver-function deconvolutions on plain numpy arrays.

Conventions shared by both methods
----------------------------------
- ``response`` is the component that is deconvolved (R/Q/T for P receiver functions) and
  ``source`` the one used as source estimate (Z/L for P receiver functions).
- ``gauss`` is the standard deviation, in Hz, of the Gaussian low-pass filter
  G(f) = exp(-0.5 * ((f - w0) / gauss)**2). G = 0.607 at f = w0 +/- gauss.
  (The classic Langston "a" parameter in rad/s corresponds to gauss = a / (sqrt(2) * pi):
  a = 2.5  ->  gauss ~ 0.56 Hz, a = 1.0 -> gauss ~ 0.23 Hz.)
- ``w0`` (Hz) centres the Gaussian; 0 gives the usual low-pass filter.
- ``tshift`` (s): the zero lag of the receiver function is placed tshift seconds after the first
  sample, so the time axis of the output is t = -tshift + i * delta.
- The output has the same number of samples as ``response``.
"""

import numpy as np
from scipy.fft import fft, ifft, rfft, irfft, rfftfreq, fftfreq, next_fast_len

__all__ = ["gaussian_filter", "waterlevel_deconvolution", "iterative_deconvolution",
           "hann_taper", "rf_time_axis"]


def rf_time_axis(npts, delta, tshift):
    """Time axis of a receiver function: t = -tshift + i * delta (i = 0 .. npts-1)."""
    return -tshift + np.arange(npts) * delta


def hann_taper(arr, max_percentage=0.05):
    """
    Hann taper of ``max_percentage`` of the length at each end (as SAC's taper).
    Returns a tapered copy.
    """
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    taper_length = int(max_percentage * n)
    if n == 0:
        raise ValueError("Array is empty.")
    if taper_length < 2:
        return arr.copy()
    hann = 0.5 * (1 - np.cos(np.pi * np.arange(taper_length) / (taper_length - 1)))
    taper = np.ones(n)
    taper[:taper_length] = hann
    taper[-taper_length:] = hann[::-1]
    return arr * taper


def gaussian_filter(freq, gauss, w0=0.0):
    """
    Gaussian filter G(f) = exp(-0.5 * ((|f| - w0) / gauss)**2), f and w0 in Hz.

    |f| is used so the same function serves one-sided (rfft) and two-sided (fft) frequency axes.
    """
    if gauss is None or gauss <= 0:
        return np.ones_like(freq, dtype=np.float64)
    return np.exp(-0.5 * ((np.abs(freq) - w0) / gauss) ** 2)


def _source_peak(delta, gauss, w0, nfft):
    """Peak amplitude of the Gaussian pulse (source deconvolved by itself) for 'source' normalisation."""
    freq = rfftfreq(nfft, d=delta)
    g = gaussian_filter(freq, gauss, w0)
    return np.max(np.abs(irfft(g, n=nfft))) / delta


def waterlevel_deconvolution(response, source, delta, gauss=1.0, water_level=0.01, tshift=5.0,
                             w0=0.0, normalize="max"):
    """
    Frequency-domain water-level deconvolution (Clayton & Wiggins, 1976; Langston, 1979).

        RF(f) = R(f) S*(f) / max(|S(f)|^2, c * max|S|^2) * G(f) * exp(-i 2 pi f tshift)

    Parameters
    ----------
    response, source : array
        Response (numerator) and source (denominator) components, same sampling.
    delta : float
        Sampling interval (s).
    gauss : float
        Gaussian width in Hz (see module docstring).
    water_level : float
        Water level c, as a fraction of the maximum source power.
    tshift : float
        Time (s) of the zero lag after the first sample.
    w0 : float
        Centre (Hz) of the Gaussian filter.
    normalize : {'max', 'source', 'none'}
        'max': divide by the maximum absolute value. 'source': divide by the peak of the Gaussian
        pulse (the source deconvolved by itself), so amplitudes are relative to the direct wave.
        'none': amplitudes in 1/s (spike train convolved with G, divided by delta).

    Returns
    -------
    rf : array, same length as response.
    """
    response = np.asarray(response, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    npts = len(response)
    nfft = next_fast_len(2 * max(npts, len(source)))

    r_spec = rfft(response, nfft)
    s_spec = rfft(source, nfft)
    freq = rfftfreq(nfft, d=delta)

    power = (s_spec * np.conj(s_spec)).real
    denom = np.maximum(power, water_level * np.max(power))
    denom[denom == 0] = 1.0  # all-zero source
    g = gaussian_filter(freq, gauss, w0)
    shift = np.exp(-2j * np.pi * freq * tshift)

    rf = irfft(r_spec * np.conj(s_spec) / denom * g * shift, n=nfft)[:npts] / delta
    return _normalize(rf, normalize, delta, gauss, w0, nfft)


def _normalize(rf, normalize, delta, gauss, w0, nfft):
    normalize = (normalize or "none")
    if normalize is True:
        normalize = "max"
    normalize = str(normalize).lower()
    if normalize == "max":
        peak = np.max(np.abs(rf))
        return rf / peak if peak > 0 else rf
    if normalize == "source":
        return rf / _source_peak(delta, gauss, w0, nfft)
    if normalize in ("none", "false"):
        return rf
    raise ValueError(f"Unknown normalize option '{normalize}' (use 'max', 'source' or 'none')")


def iterative_deconvolution(response, source, delta, gauss=1.0, tshift=5.0, max_iterations=400,
                            min_error_change=0.001, w0=0.0, normalize="max", mute_shift=False):
    """
    Iterative time-domain deconvolution (Ligorria & Ammon, 1999).

    A spike train is built iteratively by least squares, so that the spike train convolved with the
    (Gaussian-filtered) source fits the (Gaussian-filtered) response.

    Parameters
    ----------
    response, source, delta, gauss, tshift, w0, normalize :
        As in :func:`waterlevel_deconvolution`.
    max_iterations : int
        Maximum number of spikes.
    min_error_change : float
        Stop when the misfit improves by less than this (in percent) between iterations.
    mute_shift : bool
        Do not allow spikes at negative lags (before the direct arrival).

    Returns
    -------
    rf : array
        Receiver function, same length as response.
    iterations : int
        Number of iterations used.
    fit : float
        Percentage of the filtered response explained by the model (100 * (1 - misfit)).
    """
    r0 = np.asarray(response, dtype=np.float64)
    src = np.asarray(source, dtype=np.float64)
    npts = len(r0)
    sampling_rate = 1.0 / delta
    nfft = next_fast_len(2 * npts)

    freq = fftfreq(nfft, d=delta)
    gauss_f = gaussian_filter(freq, gauss, w0)

    r_flt = ifft(fft(r0, nfft) * gauss_f).real
    s_spec_flt = fft(src, nfft) * gauss_f
    power_s = np.sum(ifft(s_spec_flt).real ** 2)
    power_r = np.sum(r_flt ** 2)

    p0 = np.zeros(nfft)
    if power_s == 0 or power_r == 0:
        return np.zeros(npts), 0, 0.0

    rem_flt = r_flt.copy()
    it = 0
    sumsq_i = 1.0
    sumsq = 1.0
    d_error = 100 * power_r + min_error_change
    # Lags from npts on are negative lags (wrap-around); keep the ones within tshift
    mute_min = npts
    mute_max = nfft if mute_shift else nfft - int(tshift * sampling_rate)
    while abs(d_error) > min_error_change and it < max_iterations:
        rs = ifft(fft(rem_flt) * np.conj(s_spec_flt)).real
        rs = rs / power_s / delta
        rs[mute_min:mute_max] = 0
        i1 = np.argmax(np.abs(rs))
        p0[i1] += rs[i1]
        p_flt = ifft(fft(p0) * s_spec_flt).real * delta
        rem_flt = r_flt - p_flt
        sumsq = np.sum(rem_flt ** 2) / power_r
        d_error = 100 * (sumsq_i - sumsq)
        sumsq_i = sumsq
        it += 1

    shift = np.exp(-2j * np.pi * freq * tshift)
    rf = ifft(fft(p0) * gauss_f * shift).real[:npts]
    fit = 100.0 * (1.0 - sumsq)
    return _normalize(rf, normalize, delta, gauss, w0, nfft), it, fit
