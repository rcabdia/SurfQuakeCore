#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
processing_methods

"""

import copy
import os
import warnings

import scipy, numpy as np
import math
import pywt
from matplotlib import pyplot as plt
from numba import njit
from obspy import UTCDateTime, Trace, Stream, read
from obspy.signal.cross_correlation import correlate_template
from obspy.signal.polarization import flinn
from obspy.signal.trigger import classic_sta_lta, recursive_sta_lta, z_detect
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter, sosfiltfilt, bessel, ellip, cheby2, cheby1, sosfilt, periodogram
from surfquakecore.utils.obspy_utils import Filters
from obspy.signal.filter import envelope
try:
    from surfquakecore.cython_module.whiten import whiten_aux
except:
    print("Whitenning no compiled. Install gcc compiler and reinstall surfquake")
from typing import Union, Sequence

def _distance_from_header(tr):
    """Epicentral distance in km from tr.stats.geodetic['geodetic'][0], or None."""
    geodetic = tr.stats.get("geodetic", None)
    vals = geodetic.get("geodetic", None) if geodetic else None
    if vals is not None and len(vals) >= 1:
        try:
            dist = float(vals[0])
        except (TypeError, ValueError):
            return None
        if np.isfinite(dist) and dist >= 0:
            return dist
    sac = tr.stats.get("sac", None)
    if sac is not None and "dist" in sac:
        dist = float(sac["dist"])
        if np.isfinite(dist) and dist >= 0 and dist != -12345.0:
            return dist
    return None


def q_correction_gain(freqs, q=1.0, r=0.0, c=1.0, eta=0.0, fref=1.0, fmax=None, max_gain=None):
    """
    Amplitude gain of SAC's RQ correction:  G(f) = exp( pi * R * f / (Q(f) * C) ),
    with Q(f) = q * (f / fref)**eta  (eta = 0 -> constant Q, exactly as SAC).

    Parameters
    ----------
    freqs : array of frequencies (Hz, >= 0)
    q, r, c : quality factor, distance (km), group velocity (km/s)
    eta : frequency exponent of Q (0 <= eta < 1)
    fref : reference frequency of q when eta != 0 (Hz)
    fmax : above fmax the gain is held at G(fmax) instead of growing (Hz)
    max_gain : upper clip of the gain (linear, e.g. 100)

    Returns
    -------
    gain : ndarray, same shape as freqs (G(0) = 1)
    """
    if q <= 0:
        raise ValueError("q must be > 0")
    if c <= 0:
        raise ValueError("c (group velocity) must be > 0")
    if r < 0:
        raise ValueError("r (distance) must be >= 0")
    if not 0.0 <= eta < 1.0:
        raise ValueError("eta must be in [0, 1)")
    if fref <= 0:
        raise ValueError("fref must be > 0")
    if max_gain is not None and max_gain < 1.0:
        raise ValueError("max_gain must be >= 1")

    f = np.asarray(freqs, dtype=float)
    if fmax is not None:
        f = np.minimum(f, float(fmax))

    # f / Q(f) = f**(1-eta) * fref**eta / q  -> written this way it is finite at f = 0
    exponent = np.pi * r * f ** (1.0 - eta) * fref ** eta / (q * c)

    limit = np.log(max_gain) if max_gain is not None else 700.0   # 700 ~ float64 overflow
    if max_gain is None and np.any(exponent > limit):
        warnings.warn("remove_q: correction overflows; it was clipped at exp(700). "
                      "Use fmax or max_gain.")
    return np.exp(np.minimum(exponent, limit))


def remove_q(trace, q=1.0, r=0.0, c=1.0, eta=0.0, fref=1.0, fmax=None, max_gain=None,
             taper_pct=0.05, taper_type="cosine", pad_to_pow2=True, inplace=False):
    """
    Remove the anelastic (Q) attenuation from a trace. Port of SAC's RQ command.

        AMP_corrected(f) = AMP_uncorrected(f) * exp( pi * R * f / (Q * C) )

    SAC applies this to a spectral (amplitude-phase) file. Here the trace is a time
    series, so it is transformed with an FFT, its amplitude spectrum is multiplied by
    the gain, the phase is kept, and the result is transformed back. As in SAC the
    correction is zero-phase (no Q dispersion) and the DC gain is 1.

    Parameters
    ----------
    trace : obspy.Trace
    q : float
        Nondimensional quality factor (SAC default 1).
    r : float or "header"
        Source-station distance in km (SAC default 0, i.e. no correction).
        "header" reads it from tr.stats.geodetic['geodetic'][0] (or tr.stats.sac.dist).
    c : float
        Group velocity in km/s (SAC default 1).
    eta : float
        Optional frequency dependence Q(f) = q * (f/fref)**eta (not in SAC; eta=0 = SAC).
    fref : float
        Reference frequency (Hz) for q when eta != 0.
    fmax : float, optional
        Hold the gain constant above fmax (Hz). Recommended: the gain grows
        exponentially, so noise above the signal band is strongly amplified.
    max_gain : float, optional
        Clip the gain at this linear value (like a water level).
    taper_pct, taper_type : taper applied before the FFT (taper_pct=0 disables it).
    pad_to_pow2 : zero-pad to the next power of 2 (also limits wrap-around).
    inplace : modify `trace` instead of a copy.

    Returns
    -------
    obspy.Trace with the corrected data. The maximum gain applied is in
    tr.stats.remove_q (pop it if the header will be written to file).
    """
    tr = trace if inplace else trace.copy()

    if isinstance(r, str):
        if r.lower() != "header":
            raise ValueError("r must be a number (km) or 'header'")
        r_km = _distance_from_header(tr)
        if r_km is None:
            raise ValueError(f"{tr.id}: no distance in the header (tr.stats.geodetic); "
                             f"give r explicitly")
    else:
        r_km = float(r)

    n_orig = tr.stats.npts
    if n_orig < 2:
        raise ValueError(f"{tr.id}: trace too short")

    data = tr.data.astype(np.float64)
    if taper_pct and taper_pct > 0:
        tmp = Trace(data=data.copy(), header={"delta": tr.stats.delta})
        tmp.taper(max_percentage=taper_pct, type=taper_type)
        data = tmp.data

    n_pad = 2 ** int(np.ceil(np.log2(n_orig))) if pad_to_pow2 else n_orig
    freqs = np.fft.rfftfreq(n_pad, d=tr.stats.delta)
    gain = q_correction_gain(freqs, q=q, r=r_km, c=c, eta=eta, fref=fref,
                             fmax=fmax, max_gain=max_gain)

    # real, positive gain: scales |X(f)| and leaves the phase untouched (SAC: amph format)
    spectrum = np.fft.rfft(data, n=n_pad) * gain
    tr.data = np.fft.irfft(spectrum, n=n_pad)[:n_orig]

    tr.stats.remove_q = {"q": q, "r": r_km, "c": c, "eta": eta,
                         "max_gain_applied": float(gain.max())}
    return tr

def resolve_reference_index(stream, reference=0):
    """
    Position of the reference (master) trace in the stream.

    Parameters:
        stream: obspy Stream or list of Trace
        reference: int index, or str with the trace id ("NET.STA.LOC.CHA").
            A string made of digits (e.g. "2", as read from the command line)
            is taken as an index unless it matches a trace id.

    Returns:
        int: index of the reference trace.

    Raises:
        ValueError: the id is not in the stream, or it appears more than once.
        IndexError: the index is out of range.
        TypeError: reference is neither int nor str.
    """
    n = len(stream)

    if isinstance(reference, str):
        ids = [tr.id for tr in stream]
        matches = [i for i, tr_id in enumerate(ids) if tr_id == reference.strip()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Reference id '{reference}' appears {len(matches)} times in the stream "
                             f"(positions {matches}); use an index instead.")
        if reference.strip().lstrip("-").isdigit():
            reference = int(reference)
        else:
            raise ValueError(f"Reference id '{reference}' not found in the stream. "
                             f"Available ids: {ids}")

    # bool is a subclass of int: reject it explicitly
    if isinstance(reference, bool) or not isinstance(reference, (int, np.integer)):
        raise TypeError(f"Reference must be an int index or a trace id string, "
                        f"got {type(reference).__name__}")

    if not 0 <= reference < n:
        raise IndexError(f"Reference index {reference} out of range (stream has {n} traces)")

    return int(reference)

def next_power_of_2(n):
    """
    Return next power of 2 greater than or equal to n
    """
    n = math.ceil(n)
    return 2 ** (n - 1).bit_length()

def reverse(tr):
    """
    Reverse the data points of a seismic trace in-place (time-reversal).

    Parameters
    ----------
    tr : obspy.core.trace.Trace
        Seismic trace whose data array will be reversed.

    Returns
    -------
    obspy.core.trace.Trace
        The same trace object, with tr.data reversed.
    """
    tr.data = tr.data[::-1]

    return tr

def flip(tr):
    """
    Flip the polarity of a seismic trace in-place (amplitude inversion).

    Parameters
    ----------
    tr : obspy.core.trace.Trace
        Seismic trace whose data values will be inverted.

    Returns
    -------
    obspy.core.trace.Trace
        The same trace object, with tr.data multiplied by -1.
    """
    tr.data = tr.data * -1
    return tr

def filter_trace(trace, type, fmin, fmax, **kwargs):
    """
        Filter an ObsPy Trace using standard and advanced filters.
        Supports Butterworth, Chebyshev I & II, Elliptic, Bessel.

        Parameters:
            trace: ObsPy Trace object.
            trace_filter: Filter type as string or enum.
            f_min, f_max: Bandpass frequency limits (Hz).
            corners: Number of poles (default: 4).
            zerophase: Apply filter forward and backward (default: True).
            ripple: Optional ripple for Chebyshev/Elliptic filters.

        Returns:
            True if success, False if bad parameters.
        """
    if type != Filters.Default:
        tf = type.lower()

        if tf in ["bandpass", "bandstop"]:
            if not (fmax > fmin):
                print("Bad frequency range: f_max must be > f_min for band filters.")
                return False

        elif tf in ["highpass"]:
            if fmin <= 0:
                print("Invalid highpass cutoff: f_min must be > 0.")
                return False

        elif tf in ["lowpass"]:
            if fmax <= 0:
                print("Invalid lowpass cutoff: f_max must be > 0.")
                return False

        corners = kwargs.pop("corners", 4)
        zerophase = kwargs.pop("zerophase", True)
        ripple = kwargs.pop("ripple", 1)  # in dB
        rp = kwargs.pop("rp", 0.5)  # Passband ripple
        rs = kwargs.pop("rs", 60)  # Stopband attenuation
        sr = trace.stats.sampling_rate
        nyq = 0.5 * sr
        wp = [fmin / nyq, fmax / nyq]  # normalized passband
        trace.detrend(type="simple")
        trace.taper(max_percentage=0.05, type="cosine")

        if type.lower() in ["bandpass", "bandstop"]:
            trace.filter(type, freqmin=fmin, freqmax=fmax, corners=corners, zerophase=zerophase)

        elif type.lower() in ["highpass"]:
            trace.filter(type, freq=fmin, corners=corners, zerophase=zerophase)

        elif type.lower() in ["lowpass"]:
            trace.filter(type, freq=fmax, corners=corners, zerophase=zerophase)

        elif type.lower() == "cheby1":

            sos = cheby1(N=corners, rp=ripple, Wn=wp, btype='band', output='sos')

            trace.data = sosfiltfilt(sos, trace.data) if zerophase else sosfilt(sos, trace.data)

        elif type.lower() == "cheby2":
            sos = cheby2(N=corners, rs=rs, Wn=wp, btype='band', output='sos')
            trace.data = sosfiltfilt(sos, trace.data) if zerophase else sosfilt(sos, trace.data)

        elif type.lower() == "elliptic":
            sos = ellip(N=corners, rp=rp, rs=rs, Wn=wp, btype='band', output='sos')
            trace.data = sosfiltfilt(sos, trace.data) if zerophase else sosfilt(sos, trace.data)

        elif type.lower() == "bessel":
            # Warning: Bessel filters are not typically available in 'sos' format for all scipy versions
            sos = bessel(N=corners, Wn=wp, btype='band', norm='phase', output='sos')
            trace.data = sosfiltfilt(sos, trace.data) if zerophase else sosfilt(sos, trace.data)

        else:
            print(f"Unsupported filter type: {type}")
            return False

    return trace

def spectral_integration(trace, pad_to_pow2=True, taper_type='cosine', taper_pct=0.05):
    """
    Integrate a seismic signal in the frequency domain with preprocessing.

    Parameters:
        trace : ObsPy Trace object
        lp_freq : Lowpass filter cutoff frequency (Hz) to suppress drift #No implemented
        pad_to_pow2 : Zero-pad to next power of 2 (improves FFT efficiency)
        taper_type : 'cosine', 'hann', etc. taper before FFT
        taper_pct : Taper percentage (e.g., 0.05 = 5%)

    Returns:
        Modified trace (in-place)
    """
    # Copy original data for safety
    tr = trace.copy()

    # Remove mean and apply taper
    tr.detrend(type='demean')
    tr.taper(max_percentage=taper_pct, type=taper_type)

    # Original parameters
    n_orig = tr.stats.npts
    dt = tr.stats.delta

    # Zero-pad to next power of 2 for spectral resolution
    n_pad = 2 ** int(np.ceil(np.log2(n_orig))) if pad_to_pow2 else n_orig
    f = np.fft.rfftfreq(n_pad, d=dt)

    # FFT and scale spectrum
    spectrum = np.fft.rfft(tr.data, n=n_pad)
    scale = np.ones_like(f, dtype=np.complex128)
    scale[1:] = 1 / (1j * 2 * np.pi * f[1:])
    scale[0] = 0.0  # remove DC

    # Integrate in frequency domain
    spectrum_integrated = spectrum * scale
    tr.data = np.fft.irfft(spectrum_integrated, n=n_pad)[:n_orig]

    # # Final lowpass filter to remove accumulated drift (e.g., from low-f noise)
    # tr.filter("lowpass", freq=lp_freq, corners=4, zerophase=True)

    return tr


def spectral_derivative(trace, taper_pct=0.05, taper_type="cosine", pad_to_pow2=True):
    """
    Compute the first derivative of a signal in the frequency domain.

    Parameters:
        trace : ObsPy Trace object
        hp_freq : Optional highpass cutoff frequency (Hz) to remove amplified high-frequency noise
        taper_pct : Taper percentage (e.g., 0.05 = 5%)
        taper_type : Taper window type ('cosine', 'hann', etc.)
        pad_to_pow2 : Whether to zero-pad to next power of 2 before FFT

    Returns:
        Modified trace with differentiated signal
    """
    tr = trace.copy()

    # Demean and taper
    tr.detrend(type="demean")
    tr.taper(max_percentage=taper_pct, type=taper_type)

    # Set up time parameters
    n_orig = tr.stats.npts
    dt = tr.stats.delta
    fs = 1 / dt
    n_pad = 2 ** int(np.ceil(np.log2(n_orig))) if pad_to_pow2 else n_orig

    # Frequency array
    freqs = np.fft.rfftfreq(n_pad, d=dt)

    # FFT of the signal
    spectrum = np.fft.rfft(tr.data, n=n_pad)

    # Differentiate in frequency domain: d/dt <-> i·2πf
    spectrum_diff = (1j * 2 * np.pi * freqs) * spectrum
    tr.data = np.fft.irfft(spectrum_diff, n=n_pad)[:n_orig]

    # Optional post-highpass filter to reduce HF noise if needed
    # if hp_freq is not None:
    #     tr.filter("highpass", freq=hp_freq, corners=4, zerophase=True)

    return tr


def wiener_smoothing(tr, time_window, noise_power):
    """
    Adaptive (local) Wiener noise filter, scipy.signal.wiener.

    time_window : local window [s]; 0 -> scipy default (3 samples).
                  Converted to an odd number of samples (>= 3).
    noise_power : noise level as a multiple of the trace std; 0 -> noise
                  power estimated by scipy (mean of the local variance).
                  scipy expects a power, so (noise_power * std)**2 is passed.
    """
    data = np.asarray(tr.data, dtype=np.float64)

    mysize = None
    if time_window and time_window > 0:
        mysize = max(3, int(round(time_window * tr.stats.sampling_rate)))
        if mysize % 2 == 0:
            mysize += 1  # odd window -> centred on each sample

    noise = None
    if noise_power and noise_power > 0:
        noise = (noise_power * np.std(data)) ** 2  # std multiple -> variance (no int cast)

    tr.data = scipy.signal.wiener(data, mysize=mysize, noise=noise)
    return tr


def add_frequency_domain_noise(trace, noise_type='white', SNR_dB=None, seed=None):
    """
    Adds white or colored noise (frequency-shaped) to an ObsPy Trace.

    Parameters:
    ----------
    trace : obspy.Trace
        Trace object to which noise will be added (in-place).
    noise_type : str
        Type of noise: 'white', 'pink', 'brown', 'blue' or 'violet'.
    exponent : float
        Exponent for custom noise: noise PSD ~ 1/f^exponent (used if noise_type='custom').
        Examples:
            - white  → 0
            - pink   → 1
            - brown  → 2
            - blue   → -1
            - violet → -2
    SNR_dB : float or None
        If given, the noise will be scaled to achieve the specified signal-to-noise ratio in dB.
    seed : int or None
        Seed for reproducibility.

    Returns:
    --------
    trace : obspy.Trace
        Trace object with added noise.
    """

    if seed is not None:
        np.random.seed(seed)

    # Get signal parameters
    npts = len(trace.data)
    delta = trace.stats.delta
    signal = trace.data.astype(np.float64)
    freqs = np.fft.rfftfreq(npts, d=delta)

    # Choose exponent from predefined types
    type_to_exponent = {
        'white': 0,
        'pink': 1,
        'brown': 2,
        'blue': -1,
        'violet': -2
    }

    if noise_type not in type_to_exponent:
        raise ValueError(f"Unsupported noise type: {noise_type}")

    alpha = type_to_exponent[noise_type]

    # Generate white noise
    white = np.random.randn(npts)
    white_fft = np.fft.rfft(white)

    # Shape the spectrum
    scale = np.where(freqs == 0, 1.0, freqs ** (alpha / 2))
    shaped_fft = white_fft / scale

    # Back to time domain
    noise = np.fft.irfft(shaped_fft, n=npts)

    # Match SNR if requested
    if SNR_dB is not None:
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        target_noise_power = signal_power / (10 ** (SNR_dB / 10))
        noise *= np.sqrt(target_noise_power / noise_power)

    # Add to trace
    trace.data = signal + noise
    return trace

def whiten_new(tr, freq_width=0.02, taper_edge=True):
    """
    Apply spectral whitening to a seismic trace.

    Parameters:
    -----------
    tr : obspy.Trace
        Input trace to be whitened.
    freq_width : float, optional
        Frequency smoothing window width [Hz] on both sides. Default is 0.02 Hz.

    Returns:
    --------
    obspy.Trace
        Whitened trace (amplitude spectrum flattened; phase preserved).
    """
    try:
        fs = tr.stats.sampling_rate
        N = tr.count()
        D = 2 ** math.ceil(math.log2(N))
        freq_res = 1 / (D / fs)
        N_smooth = max(1, int(freq_width / freq_res))  # Ensure at least 1

        if N_smooth % 2 == 0:
            N_smooth += 1  # Ensure odd window for symmetric smoothing

        average_window_width = N_smooth + 1
        half_width = average_window_width // 2
        half_width_pos = half_width - 1

        # FFT of zero-padded trace
        data = tr.data
        data_f = np.fft.rfft(data, D)
        N_rfft = len(data_f)
        data_f_whiten = data_f.copy()

        index = np.arange(0, N_rfft - half_width)

        # Call Cython/Numba whitening function
        data_f_whiten = whiten_aux(
            data_f, data_f_whiten, index, half_width,
            average_window_width, half_width_pos
        )

        # Taper edges in frequency domain
        if taper_edge:
            taper = np.cos(np.linspace(np.pi / 2, np.pi, half_width)) ** 2
            taper_flip = taper[::-1]

            mean_start = np.mean(np.abs(data_f[:half_width]))
            mean_end = np.mean(np.abs(data_f[-half_width:]))

            if mean_start != 0:
                data_f_whiten[:half_width] = (data_f[:half_width] / mean_start) * taper
            if mean_end != 0:
                data_f_whiten[-half_width:] = (data_f[-half_width:] / mean_end) * taper_flip

        # Inverse FFT and trim to original length
        tr.data = np.fft.irfft(data_f_whiten)[:N]
    except Exception as e:
        print(f"Whitening failed: {e}")

    return tr

def whiten(tr, freq_width=0.05, taper_edge=True):
    """"
    freq_width: Frequency smoothing windows [Hz] / both sides
    taper_edge: taper with cosine window  the low frequencies

    return: whithened trace (Phase is not modified)
    """""

    fs = tr.stats.sampling_rate
    N = tr.count()
    D = 2 ** math.ceil(math.log2(N))
    freq_res = 1 / (D / fs)
    # N_smooth = int(freq_width / (2 * freq_res))
    N_smooth = int(freq_width / (freq_res))

    if N_smooth % 2 == 0:  # To have a central point
        N_smooth = N_smooth + 1
    else:
        pass

    # avarage_window_width = (2 * N_smooth + 1) #Denominador
    avarage_window_width = (N_smooth + 1)  # Denominador
    half_width = int((N_smooth + 1) / 2)  # midpoint
    half_width_pos = half_width - 1

    # Prefilt
    tr.detrend(type='simple')
    tr.taper(max_percentage=0.05)

    # ready to whiten
    data = tr.data
    data_f = np.fft.rfft(data, D)
    freq = np.fft.rfftfreq(D, 1. / fs)
    N_rfft = len(data_f)
    data_f_whiten = data_f.copy()
    index = np.arange(0, N_rfft - half_width, 1)

    data_f_whiten = whiten_aux(data_f, data_f_whiten, index, half_width, avarage_window_width, half_width_pos)

    # Taper (optional) and remove mean diffs in edges of the frequency domain

    wf = (np.cos(np.linspace(np.pi / 2, np.pi, half_width)) ** 2)

    if taper_edge:

        diff_mean = np.abs(np.mean(np.abs(data_f[0:half_width])) - np.mean(np.abs(data_f_whiten[half_width:])) * wf)

    else:

        diff_mean = np.abs(np.mean(np.abs(data_f[0:half_width])) - np.mean(np.abs(data_f_whiten[half_width:])))

    diff_mean2 = np.abs(
        np.mean(np.abs(data_f[(N_rfft - half_width):])) - np.mean(np.abs(data_f_whiten[(N_rfft - half_width):])))

    if taper_edge:

        data_f_whiten[0:half_width] = ((data_f[0:half_width]) / diff_mean) * wf  # First part of spectrum tapered
    else:

        data_f_whiten[0:half_width] = ((data_f[0:half_width]) / diff_mean)

    data_f_whiten[(N_rfft - half_width):] = (data_f[(N_rfft - half_width):]) / diff_mean2  # end of spectrum
    data = np.fft.irfft(data_f_whiten)
    data = data[0:N]
    tr.data = data

    return tr


def whiten_new_band_freq_single(tr, fmin: float, fmax: float, freq_width: float = 0.02, taper: bool = True,
    outside_scale: float = 1e-3, eps: float = 1e-12):

    """
    Band-limited spectral whitening of a seismic trace.

    Whitening is performed in the frequency domain by dividing the complex spectrum
    by a smoothed estimate of its magnitude within [fmin, fmax], preserving phase.

    Parameters
    ----------
    tr : obspy.Trace-like
        Input trace. Must have `tr.data` (1D array) and `tr.stats.sampling_rate`.
    fmin, fmax : float
        Whitening band edges in Hz. Must satisfy 0 <= fmin < fmax <= Nyquist.
    freq_width : float, default=0.02
        Smoothing width in Hz used to compute a running-average magnitude spectrum.
        Internally converted to an odd number of FFT bins (>=3).
    taper : bool, default=True
        If True, apply a cosine-squared taper at the band edges to reduce ringing.
    outside_scale : float, default=1e-3
        Controls spectrum outside the whitening band:
          - if 0.0: set outside-band spectrum to zero
          - else: set outside-band magnitude to outside_scale * median(in-band magnitude)
            while preserving the original phase.
    eps : float, default=1e-12
        Small constant to avoid division by zero.
    copy : bool, default=True
        If True, return a new trace object; if False, modify input trace in-place.

    Returns
    -------
    tr_out : Trace-like
        Time-domain whitened trace (length equals original).
    f : np.ndarray
        Frequency axis (Hz) for the rFFT (length D//2 + 1).
    X : np.ndarray (complex)
        Original rFFT spectrum (length D//2 + 1).
    Xw : np.ndarray (complex)
        Whitened rFFT spectrum (length D//2 + 1).

    Notes
    -----
    - Whitening flattens the amplitude spectrum inside [fmin, fmax] while keeping phase.
    - A sharp bandpass can create time-domain ringing; `taper=True` helps.
    - The result depends on smoothing width: too small => noisy whitening,
      too large => incomplete whitening.
    """

    N = tr.count()
    D = next_power_of_2(N)
    fs = float(tr.stats.sampling_rate)
    df = fs / D
    x = np.asarray(tr.data, dtype=np.float32)
    X = np.fft.rfft(x, n=D)
    f = np.fft.rfftfreq(D, d=1.0 / fs)
    band = (f >= fmin) & (f <= fmax)
    if not np.any(band):
        return X.astype(np.complex64, copy=False)

    w = max(3, int(round(freq_width / df)))
    if w % 2 == 0: w += 1
    halfw = (w - 1) // 2
    win = np.ones(w, dtype=float)

    mag = np.abs(X)
    mask = band.astype(float)
    num = np.convolve(mag * mask, win, mode="same")
    denw = np.convolve(mask, win, mode="same")
    denom = num / np.maximum(denw, eps)

    Xw = X.copy()
    sel = band & (denom > 0)
    Xw[sel] = X[sel] / np.maximum(denom[sel], eps)

    if outside_scale == 0.0:
        Xw[~band] = 0.0
    else:
        inmag = np.median(np.abs(Xw[sel])) if np.any(sel) else 1.0
        alpha = float(outside_scale) * max(inmag, eps)
        phase = X / (np.abs(X) + eps)
        Xw[~band] = alpha * phase[~band]

    if taper:
        i1 = np.argmax(band)
        i2 = len(band) - 1 - np.argmax(band[::-1])
        nsmo = min(halfw, max(1, i2 - i1 + 1))
        left = (np.cos(np.linspace(np.pi / 2, np.pi, nsmo)) ** 2)
        right = left[::-1]
        Xw[i1:i1 + nsmo] *= left
        Xw[i2 - nsmo + 1:i2 + 1] *= right

    tr.data = np.fft.irfft(Xw.astype(np.complex64, copy=False))[0:N]
    return tr


def whiten_aux(data_f, data_f_whiten, index, half_width, avarage_window_width, half_width_pos):
    return __whiten_aux(data_f, data_f_whiten, index, half_width, avarage_window_width, half_width_pos)


def __whiten_aux(data_f, data_f_whiten, index, half_width, avarage_window_width, half_width_pos):
    for j in index:
        den = np.sum(np.abs(data_f[j:j + 2 * half_width])) / avarage_window_width
        data_f_whiten[j + half_width_pos] = data_f[j + half_width_pos] / den
    return data_f_whiten


def hampel(tr, window_size, n_sigmas=3):
    """
    Hampel filter (rolling median / MAD outlier replacement).

    :param tr: obspy Trace
    :param window_size: TOTAL window length in seconds (made odd in samples)
    :param n_sigmas: threshold in robust sigmas (1.4826 * MAD), default 3
    :return: the trace with outliers replaced by the local median

    Same algorithm as cython_module/hampel.pyx: centred window; near the edges
    the window keeps its length and is shifted inside the trace.
    """
    x = np.asarray(tr.data, dtype=np.float64)
    n = x.size
    half = int(round(window_size * tr.stats.sampling_rate)) // 2
    w = 2 * half + 1
    if half < 1 or n < w:
        return tr
    k = 1.4826  # MAD -> sigma for Gaussian noise
    out = x.copy()
    for i in range(n):
        s = min(max(i - half, 0), n - w)
        win = x[s:s + w]
        med = np.median(win)
        thr = n_sigmas * k * np.median(np.abs(win - med))
        if abs(x[i] - med) > thr:
            out[i] = med
    tr.data = out
    return tr


def trace_envelope(tr, method="FULL", **kwargs):
    corner_freq = kwargs.pop("corner_freq", 0.15)
    N = len(tr.data)
    D = 2 ** math.ceil(math.log2(N))
    z = np.zeros(D - N)
    data = np.concatenate((tr.data, z), axis=0)

    ###Necesary padding with zeros
    data_envelope = envelope(data)
    data_envelope = data_envelope[0:N]
    tr.data = data_envelope

    if method == "SMOOTH":
        tr.detrend(type="simple")
        tr.taper(max_percentage=0.05)
        tr.filter(type='lowpass',freq=corner_freq, corners=3, zerophase=True)

    return tr


def normalize(tr, clip_factor=6, clip_weight=10, norm_win=10, norm_method="1bit"):
    if norm_method == 'clipping':
        lim = clip_factor * np.std(tr.data)
        tr.data[tr.data > lim] = lim
        tr.data[tr.data < -lim] = -lim

    elif norm_method == "clipping iteration":
        lim = clip_factor * np.std(np.abs(tr.data))

        # as long as still values left above the waterlevel, clip_weight
        while np.any(np.abs(tr.data) > lim):
            tr.data[tr.data > lim] /= clip_weight
            tr.data[tr.data < -lim] /= clip_weight

    elif norm_method == 'time normalization':
        # Running-absolute-mean normalization (Bensen et al., 2007):
        # w_n = mean(|d_j|) over a centred window of norm_win seconds, d_n -> d_n / w_n.
        # Weights are computed from the ORIGINAL data (no in-place feedback).
        data = np.asarray(tr.data, dtype=np.float64)
        lwin = max(3, int(round(norm_win * tr.stats.sampling_rate)))
        if lwin % 2 == 0:
            lwin += 1  # odd -> window centred on each sample
        kernel = np.ones(lwin)
        # true mean also at the edges: divide by the number of samples actually in the window
        weight = (np.convolve(np.abs(data), kernel, mode='same') /
                  np.convolve(np.ones_like(data), kernel, mode='same'))
        # zero segments (padding) -> keep 0 instead of NaN
        tr.data = np.divide(data, weight, out=np.zeros_like(data), where=weight > 0)

    elif norm_method == "1bit":
        tr.data = np.sign(tr.data)
        tr.data = np.float32(tr.data)

    return tr


def wavelet_denoise(tr, threshold=0.04, dwt='sym4'):
    """
    Wavelet denoising: soft-threshold the detail coefficients of every level.
    threshold is relative to the largest |coefficient| of each level.
    The output keeps the same npts as the input.
    """
    npts = tr.stats.npts
    w = pywt.Wavelet(dwt)
    maxlev = pywt.dwt_max_level(npts, w.dec_len)
    # Decompose into wavelet components, to the level selected:
    coeffs = pywt.wavedec(tr.data, dwt, level=maxlev)
    # approximation coeffs[0] is kept; detail coefficients are thresholded
    for i in range(1, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], threshold * np.max(np.abs(coeffs[i])), mode='soft')
    # waverec can return npts + 1 for odd lengths -> cut back to the input length
    tr.data = pywt.waverec(coeffs, dwt)[:npts]
    return tr


def smoothing(tr, type='gaussian', k=5, fwhm=0.05):
    if type == 'mean':
        # new fast and simple implementation
        k = int(k * tr.stats.sampling_rate)
        kernel = np.ones(k) / k
        tr.data = np.convolve(tr.data, kernel, mode='same')

    if type == 'gaussian':
        # new fast and simple implementation

        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        sigma_samples = sigma * tr.stats.sampling_rate
        tr.data = gaussian_filter1d(tr.data, sigma=sigma_samples)

    if type == "adaptive":
        window_length = int(k * tr.stats.sampling_rate)
        if window_length % 2 == 0:
            window_length += 1  # Ensure odd window length
        tr.data = savgol_filter(tr.data, window_length, polyorder=3, mode='nearest')

    if type == 'tkeo':
        emg = tr.data
        emgf = copy.deepcopy(emg)
        emgf[1:-1] = emg[1:-1] ** 2 - emg[0:-2] * emg[2:]

        tr.data = emgf

    return tr


def safe_downsample(trace, target_rate, max_factor=10, pre_filter=True, tolerance=0.01):
    """
    Downsample a trace to target_rate in steps, applying filtering.

    Parameters:
    - trace: ObsPy Trace object
    - target_rate: Final desired sampling rate (Hz)
    - max_factor: Maximum downsample ratio per step (e.g., 10)
    - pre_filter: Apply anti-aliasing lowpass filter before each step
    - tolerance: Allowable fractional difference from target_rate
    """
    from obspy import Trace
    import copy

    tr = trace.copy()

    while tr.stats.sampling_rate > target_rate * (1 + tolerance):
        current_rate = tr.stats.sampling_rate
        factor = min(current_rate / target_rate, max_factor)
        new_rate = current_rate / factor
        f_nyquist = new_rate * 0.5

        if pre_filter:
            tr.detrend("demean")
            tr.taper(max_percentage=0.05, type="hamming")
            tr.filter("lowpass", freq=0.9 * f_nyquist, corners=4, zerophase=True)

        tr.resample(new_rate)

    return tr

def trim_trace(trace, config):

    """
    Trim a single trace based on a mode: 'reference', 'phase', or 'absolute'.

    Parameters
    ----------
    trace : obspy.Trace
        The trace to be trimmed.

    mode : str
        One of: 'reference', 'phase', or 'absolute'.

    config : dict
          * Depending on the selected config key method
        - If method == 'reference': (config[time_before], config[time_after])
        - If method == 'phase': (config[phase_name], config[time_before], config[time_after])
        - If method == 'absolute': (start_time_str, end_time_str)

    Returns
    -------
    obspy.Trace
        A trimmed copy of the original trace.

    Raises
    ------
    ValueError if mode or arguments are invalid, or trimming cannot be done.
    """

    method = config["method"]
    if config["method"] == "reference":
        time_before, time_after = float(config["t_before"]), float(config["t_after"])
        references = getattr(trace.stats, "references", [])
        if not references:
            raise ValueError("No references found in trace.stats.references")
        ref_time = UTCDateTime(references[-1])
        t1 = ref_time - time_before
        t2 = ref_time + time_after

    elif config["method"] == "phase":

        phase_name = config["phase_name"]
        time_before, time_after = float(config["t_before"]), float(config["t_after"])
        picks = getattr(trace.stats, "picks", [])

        phase_time = next((p["time"] for p in picks if p.get("phase") == phase_name), None)
        if not phase_time:
            raise ValueError(f"Phase '{phase_name}' not found in trace.stats.picks")

        phase_time = UTCDateTime(phase_time)
        t1 = phase_time - time_before
        t2 = phase_time + time_after

    elif config["method"] == "absolute":
        try:
            t1 = UTCDateTime(config["start"])
            t2 = UTCDateTime(config["end"])
        except Exception as e:
            raise ValueError(f"Invalid datetime format: {e}")

    else:
        raise ValueError(f"Unsupported method: {method}")

    try:
        return trace.trim(starttime=t1, endtime=t2, pad=config["pad"], fill_value=config["fill_value"])
    except Exception as e:
        raise ValueError(f"Trimming failed: {e}")

def compute_entropy_trace(tr: Trace, win: float = 2.0, overlap: float = 0.5,
                          normalize: bool = True) -> Trace:
    """
    Compute spectral entropy over sliding overlapping windows and return as a Trace
    resampled to match the original trace length.

    Parameters
    ----------
    tr : obspy.Trace
        Input seismic trace.
    win : float
        Window length in seconds.
    overlap : float
        Fractional overlap between windows (e.g., 0.5 for 50% overlap).
    normalize : bool
        Normalize entropy values between 0 and 1.
    plot : bool
        Show a plot of the entropy time series.

    Returns
    -------
    obspy.Trace
        A new trace with the spectral entropy time series resampled to match the input trace.
    """
    tr = tr.copy()
    tr.detrend("linear")
    data = tr.data
    dt = tr.stats.delta
    fs = 1.0 / dt
    npts = len(data)

    win_samples = int(win / dt)
    step_samples = max(1, int(win_samples * (1 - overlap)))

    entropy_vals = []
    entropy_times = []

    for start in range(0, npts - win_samples + 1, step_samples):
        segment = data[start:start + win_samples]
        _, psd = periodogram(segment, fs=fs, window="hamming")
        psd_norm = psd / np.sum(psd)
        psd_norm = np.where(psd_norm == 0, 1e-12, psd_norm)  # avoid log(0)
        entropy = -np.sum(psd_norm * np.log2(psd_norm))
        if normalize:
            entropy /= np.log2(len(psd_norm))

        entropy_vals.append(entropy)
        entropy_times.append(start + win_samples // 2)

    # Resample to match original length using linear interpolation
    entropy_vals = np.array(entropy_vals)
    entropy_times = np.array(entropy_times)

    interp_func = interp1d(entropy_times, entropy_vals, bounds_error=False,
                           fill_value=(entropy_vals[0], entropy_vals[-1]))

    full_times = np.arange(npts)
    entropy_resampled = interp_func(full_times)

    # Create output Trace
    entropy_trace = Trace(data=entropy_resampled.astype(np.float32), header=tr.stats.copy())

    return entropy_trace


def compute_snr(tr, method, sign_win: float = 5, noise_win: float = 30):

    # ObsPy needs the window lengths as whole numbers of samples
    nsta = int(round(sign_win * tr.stats.sampling_rate))
    nlta = int(round(noise_win * tr.stats.sampling_rate))
    if method == "classic":
        tr.data = classic_sta_lta(tr.data, nsta, nlta)
    elif method == "recursive":
        tr.data = recursive_sta_lta(tr.data, nsta, nlta)
    elif method == "z_detect":
        tr.data = z_detect(tr.data, nsta)
    return tr

def downsample_trace(trace, factor=10, to_int=False, scale_target=1000):
    """
    Downsample an ObsPy Trace and optionally convert data to scaled integers.

    Parameters
    ----------
    trace : obspy.Trace
        Input trace to downsample.
    factor : int
        Downsampling factor (e.g., 10 takes every 10th sample).
    to_int : bool
        If True, scale data and convert to int32.
    scale_target : float
        Target maximum amplitude after scaling for int conversion.

    Returns
    -------
    obspy.Trace
        Downsampled (and optionally integer-converted) trace.
    """

    # Downsample data
    downsampled_data = trace.data[::factor]
    new_sampling_rate = trace.stats.sampling_rate / factor

    # Scale to integer if requested
    if to_int:
        max_amp = np.max(np.abs(downsampled_data)) or 1.0
        scale = scale_target / max_amp
        downsampled_data = (downsampled_data * scale).astype(np.int32)

    # Create new Trace with updated metadata
    new_trace = trace.copy()
    new_trace.data = downsampled_data
    new_trace.stats.sampling_rate = new_sampling_rate
    new_trace.stats.npts = len(downsampled_data)

    return new_trace


def apply_cross_correlation(stream, reference=0, mode='full', normalize='full', trim=True, conv=False):
    """
        Cross-correlate all traces in the stream with respect to a reference trace.

        Parameters:
            stream: Original Stream (it is copied, the original is not modified)
            reference: index of the reference trace, or its trace id
                "NET.STA.LOC.CHA" (default: 0)
            mode: correlation mode ('full', 'valid', 'same')
            normalize: normalization type (default: 'full')
            trim: if True, all traces are trimmed to the common time window (default: True)
            conv: if True, performs convolution instead of correlation

        Returns:
            Stream: New stream with correlation functions as Trace objects.
        """

    st = Stream(list(stream)).copy()  # accepts a Stream or a plain list of Trace

    if len(st) == 0:
        print("[WARNING] Empty stream for cross-correlation")
        return Stream()

    # Resolve before trimming: the id/index refers to the input stream
    reference = resolve_reference_index(st, reference)

    # Ensure uniform sampling rate and trim to common time window and ensure aligned length
    sr = st[0].stats.sampling_rate

    if trim:
        for tr in st:
            if tr.stats.sampling_rate != sr:
                raise ValueError("Inconsistent sampling rates in stream.")

        common_start = max(tr.stats.starttime for tr in st)
        common_end = min(tr.stats.endtime for tr in st)
        st.trim(starttime=common_start, endtime=common_end, pad=True, fill_value=0)

        npts = st[0].stats.npts  # <-- take it from the trimmed stream, any trace
        for tr in st:
            if tr.stats.npts != npts:
                raise ValueError("Traces do not have same number of samples after trimming.")
    else:
        # In flexible mode, no trimming
        pass  # Traces may have different start times or lengths

    ref_trace = st[reference]
    cc_stream = Stream()

    for i, tr in enumerate(st):
        try:
            if conv:
                tr = reverse(tr)
                cc = correlate_template(tr, ref_trace, mode=mode, normalize=None, demean=True, method='auto')
            else:
                cc = correlate_template(tr, ref_trace, mode=mode, normalize=normalize, demean=True, method='auto')
        except Exception as e:
            print(f"[WARNING] Failed to correlate {tr.id} with {ref_trace.id}: {e}")
            continue

        cc_tr = Trace(data=cc)
        cc_tr.stats.sampling_rate = sr
        cc_tr.stats.network = tr.stats.network
        cc_tr.stats.station = ref_trace.stats.station + "_" + tr.stats.station
        cc_tr.stats.channel = tr.stats.channel[0:1] + "X" + tr.stats.channel[-1]
        cc_tr.stats.correlation_with = ref_trace.id
        cc_tr.stats.original_trace = tr.id
        cc_tr.stats.is_autocorrelation = (i == reference)

        if trim:
            # sample index of zero lag in the correlate_template output
            n_ref, n_dat = len(ref_trace.data), len(tr.data)
            if mode == 'full':
                c = n_ref - 1
            elif mode == 'valid':
                c = 0
            else:  # 'same'
                c = (n_ref - 1) - (n_dat + n_ref - 1 - len(cc)) // 2
            cc_tr.stats.mid_point = (cc_tr.stats.starttime + c / cc_tr.stats.sampling_rate).timestamp

        cc_stream.append(cc_tr)

    return cc_stream

def deconvolve(stream, reference=0, water_level=0.01, gaussian_filter=None,
               tshift=0.0, normalize=True, trim=True, taper_pct=0.05):
    """
    Deconvolve all traces in the stream with respect to a reference trace using
    the water-level spectral-domain method (Clayton & Wiggins, 1976).

        D(f) = U(f) * conj(R(f)) / max(|R(f)|^2, c * max|R(f)|^2) * G(f)

    Parameters
    ----------
    stream : obspy.Stream
        Input stream (it is copied, the original is not modified).
    reference : int or str
        Index of the reference trace (the "source" being deconvolved out),
        or its trace id "NET.STA.LOC.CHA".
    water_level : float
        Water-level fraction c of the maximum reference power spectrum
        (typical 0.001-0.1). Larger = more stable but lower resolution.
    gaussian_width : float or None
        If given, applies a Gaussian low-pass G(f) = exp(-(2*pi*f)^2 / (4*a^2)),
        with a = gaussian_width (a=2.5 -> ~1 Hz, as in receiver functions).
    tshift : float
        Seconds of delay applied to the output so that acausal lags are kept.
        Output starttime is shifted by -tshift, so t=0 is zero lag.
    normalize : bool
        If True, scale so that the reference deconvolved with itself has a peak of 1.
    trim : bool
        If True, trim all traces to the common time window (as apply_cross_correlation).
    taper_pct : float
        Cosine taper fraction applied after demeaning (0 to disable).

    Returns
    -------
    Stream: deconvolved traces (same length as each input trace).
    """
    st = stream.copy()
    if len(st) == 0:
        print("[WARNING] Empty stream for deconvolution")
        return Stream()

    # Resolve before trimming: the id/index refers to the input stream
    reference = resolve_reference_index(st, reference)

    if water_level < 0:
        raise ValueError("water_level must be >= 0.")

    sr = st[0].stats.sampling_rate
    for tr in st:
        if not np.isclose(tr.stats.sampling_rate, sr):
            raise ValueError("Inconsistent sampling rates in stream.")

    if trim:
        common_start = max(tr.stats.starttime for tr in st)
        common_end = min(tr.stats.endtime for tr in st)
        st.trim(starttime=common_start, endtime=common_end, pad=True, fill_value=0)
        npts = st[0].stats.npts
        for tr in st:
            if tr.stats.npts != npts:
                raise ValueError("Traces do not have same number of samples after trimming.")

    st.detrend("demean")
    if taper_pct and taper_pct > 0:
        st.taper(max_percentage=taper_pct, type="cosine")

    ref_trace = st[reference]
    # >= 2N: linear (not circular) deconvolution, so acausal energy and tshift
    # do not wrap around into the output window
    nfft = next_power_of_2(2 * max(tr.stats.npts for tr in st))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    omega = 2.0 * np.pi * freqs

    # Reference spectrum and water-level denominator
    R = np.fft.rfft(ref_trace.data.astype(np.float64), n=nfft)
    R_pow = np.abs(R) ** 2
    if R_pow.max() == 0:
        raise ValueError("Reference trace is all zeros.")
    denom = np.maximum(R_pow, water_level * R_pow.max())

    # Optional Gaussian low-pass and time shift
    filt = np.ones_like(freqs)
    if gaussian_filter is not None:
        filt = np.exp(-omega ** 2 / (4.0 * gaussian_filter ** 2))
    if tshift:
        filt = filt * np.exp(-1j * omega * tshift)

    scale = 1.0
    if normalize:
        spike = np.fft.irfft(R * np.conj(R) / denom * filt, n=nfft)
        scale = np.max(np.abs(spike))

    dc_stream = Stream()
    for tr in st:
        try:
            U = np.fft.rfft(tr.data.astype(np.float64), n=nfft)
            d = np.fft.irfft(U * np.conj(R) / denom * filt, n=nfft)[:tr.stats.npts] / scale
        except Exception as e:
            print(f"[WARNING] Failed to deconvolve {tr.id} with {ref_trace.id}: {e}")
            continue

        dc_tr = Trace(data=d.astype(np.float32))
        dc_tr.stats.sampling_rate = sr
        dc_tr.stats.starttime = tr.stats.starttime - tshift
        dc_tr.stats.network = tr.stats.network
        dc_tr.stats.station = ref_trace.stats.station + "_" + tr.stats.station
        dc_tr.stats.channel = tr.stats.channel
        dc_stream.append(dc_tr)

    return dc_stream



def _normalize_map(mapping) -> dict:
    """YAML mapping -> clean {str: str}; None -> {}; null/''/__empty__ keys -> ''."""
    _EMPTY_KEYS = {"", "__empty__", "none", "null", "~"}
    if not mapping:
        return {}
    if not isinstance(mapping, dict):
        raise TypeError(f"Rename mapping must be a dict, got {type(mapping).__name__}: {mapping!r}")
    clean = {}
    for key, value in mapping.items():
        k = "" if key is None else str(key).strip()
        if k.lower() in _EMPTY_KEYS:
            k = ""
        if value is None:
            continue
        clean[k] = str(value).strip()
    return clean


def _lookup(mapping: dict, code: str):
    """Exact match first (empty code matches ''), then the '*' wildcard."""
    _WILDCARD = "*"
    code = (code or "").strip()
    if code in mapping:
        return mapping[code]
    return mapping.get(_WILDCARD)

def rename_trace(trace: Trace, config: dict) -> Trace:
    """
    Rename network/station/location/channel codes of a trace using a mapping config.

    config keys (all optional): networks, stations, locations, channels, components.
    Special mapping keys:
        ""  (or "__empty__", null) -> applies when the code is empty
        "*"                        -> applies to any code not matched explicitly
    """
    tr = trace.copy()
    config = config or {}

    for cfg_key, stat_key in (("networks", "network"),
                              ("stations", "station"),
                              ("locations", "location")):
        new_code = _lookup(_normalize_map(config.get(cfg_key)), tr.stats[stat_key])
        if new_code is not None:
            tr.stats[stat_key] = new_code

    channel_map = _normalize_map(config.get("channels"))
    new_cha = _lookup(channel_map, tr.stats.channel)
    if new_cha is not None:
        tr.stats.channel = new_cha
    else:
        comp_map = _normalize_map(config.get("components"))
        cha = (tr.stats.channel or "").strip()
        if comp_map and cha:
            new_comp = _lookup(comp_map, cha[-1])
            if new_comp is not None:
                tr.stats.channel = cha[:-1] + new_comp

    return tr


def particle_motion(z, n, e, save_path: str = None):

    z_data = z.data - np.mean(z.data)
    n_data = n.data - np.mean(n.data)
    e_data = e.data - np.mean(e.data)

    st = Stream(traces=[z.copy(), n.copy(), e.copy()])
    azimuth, incidence, rect, plan = flinn(st)

    t = z.stats.starttime.strftime("%Y-%m-%d %H:%M:%S")
    summary = (f"Azimuth:         {azimuth:.2f}°\n" f"Incidence:       {incidence:.2f}°\n"
               f"Rectilinearity:  {rect:.2f}\n" f"Planarity:       {plan:.2f}")
    print(summary)

    # Plot
    txt_path = os.path.join(save_path, "pm.txt")
    base_name = f"{z.id}.D.{z.stats.starttime.year}.{z.stats.starttime.julday}"
    plt_output = os.path.join(save_path, base_name)

    counter = 1
    while os.path.exists(plt_output):
        plt_output = os.path.join(save_path, f"{base_name}_{counter}")
        counter += 1

    plt_output = plt_output+".png"

    if txt_path:

        try:
            with open(txt_path, "a") as f:
                f.write(f"{z.id}, {t}, {azimuth:.2f}°,{incidence:.2f}°,{rect:.2f},{plan:.2f}\n")
            print(f"[INFO] Particle Motion results appended to {txt_path}")
        except Exception as e:
            print(f"[ERROR] Could not write to file: {e}")

        max_val = max(np.max(np.abs(z_data)), np.max(np.abs(n_data)), np.max(np.abs(e_data)))
        lim = 1.05 * max_val

        fig_part, axs = plt.subplots(2, 2, figsize=(8, 6))
        fig_part.suptitle(f"Particle Motion: {z.stats.station}", fontsize=12)

        # --- Z vs N ---
        axs[0, 0].plot(n_data, z_data, linewidth=0.5)
        axs[0, 0].set_xlabel("Radial / North")
        axs[0, 0].set_ylabel("Vertical")
        axs[0, 0].set_xlim(-lim, lim)
        axs[0, 0].set_ylim(-lim, lim)
        axs[0, 0].grid(True, which="both", ls="-", color='grey', alpha=0.4)

        # Principal polarisation axis (eigenvector of the largest eigenvalue), components (E, N, Z).
        # Its projection on each plane is the line of the motion; the incidence is the 3D angle
        # of this axis from the vertical, so it cannot be drawn with the same angle in both planes.
        eigval, eigvec = np.linalg.eigh(np.cov(np.vstack([e_data, n_data, z_data])))
        pe, pn, pz = eigvec[:, -1] * lim
        axs[0, 0].plot([-pn, pn], [-pz, pz], 'k--', linewidth=0.8)
        axs[0, 0].text(0.05 * lim, 0.9 * lim, f"Inc: {incidence:.1f}°", color='blue', fontsize=9, weight='bold')

        # --- Z vs E ---
        axs[0, 1].plot(e_data, z_data, linewidth=0.5)
        axs[0, 1].set_xlabel("Transversal / East")
        axs[0, 1].set_ylabel("Vertical")
        axs[0, 1].set_xlim(-lim, lim)
        axs[0, 1].set_ylim(-lim, lim)
        axs[0, 1].grid(True, which="both", ls="-", color='grey', alpha=0.4)
        # Add in Z–E panel
        axs[0, 1].plot([-pe, pe], [-pz, pz], 'k--', linewidth=0.8)
        axs[0, 1].text(0.05 * lim, 0.9 * lim,
                       f"Inc: {incidence:.1f}°", color='blue', fontsize=9, weight='bold')

        # --- N vs E ---
        axs[1, 0].plot(e_data, n_data, linewidth=0.5)
        axs[1, 0].set_xlabel("Transversal / East")
        axs[1, 0].set_ylabel("Radial / North")
        axs[1, 0].set_xlim(-lim, lim)
        axs[1, 0].set_ylim(-lim, lim)
        axs[1, 0].grid(True, which="both", ls="-", color='grey', alpha=0.4)

        # Add azimuth arrow
        az_rad = np.radians(azimuth)
        arrow_len = lim * 0.8
        axs[1, 0].arrow(0, 0,
                        arrow_len * np.sin(az_rad),
                        arrow_len * np.cos(az_rad),
                        width=0.01 * lim, head_width=0.05 * lim,
                        color='red', edgecolor='black', length_includes_head=True)
        axs[1, 0].text(0.05 * lim, 0.9 * lim, f"Az: {azimuth:.1f}°", color='red', fontsize=9, weight='bold')

        # --- Info box ---
        axs[1, 1].axis("off")
        summary = (f"Azimuth:         {azimuth:.2f}°\n" f"Incidence:       {incidence:.2f}°\n"
                   f"Rectilinearity:  {rect:.2f}\n" f"Planarity:       {plan:.2f}")

        axs[1, 1].text(0.05, 0.6, summary, fontsize=10, va="center", ha="left")
        plt.tight_layout()
        fig_part.savefig(plt_output, dpi=300)
        plt.close(fig_part)


def print_surfquake_trace_headers(
        sources: Union[str, Trace,
        Sequence[Union[str, Trace]]], max_columns: int = 3) -> None:
    """
    Display one trace per source, side-by-side in columns, for up to `max_columns` at a time.
    Sources can be:
      - file path (str),
      - ObsPy Trace,
      - or a sequence mixing str and Trace.
    Includes SurfQuake geodetic/event headers. Skips event info if missing.
    """

    def format_field(val, width=25):
        return str(val)[:width - 1].ljust(width)

    def format_picks(picks):
        if not picks:
            return "None"
        return ", ".join(
            f"{p.get('phase', '?')}@{UTCDateTime(p.get('time')).strftime('%Y-%m-%d %H:%M:%S')}"
            for p in picks[:2]
        )

    def format_refs(refs):
        if not refs:
            return "None"
        return ", ".join(UTCDateTime(r).strftime("%Y-%m-%d %H:%M:%S") for r in refs[:2])

    def has_arrivals(arrivals):
        return "Yes" if arrivals else "None"

    def fmt2(val):
        try:
            return f"{float(val):.2f}"
        except Exception:
            return "N/A"

    # --- Normalize inputs into a flat list of sources (path strings or (label, Trace) tuples)
    normalized = []

    if isinstance(sources, Trace):
        normalized.append((sources.id or "Trace", sources))
    elif isinstance(sources, str):
        normalized.append(sources)
    else:
        # assume iterable of str/Trace
        for item in sources:
            if isinstance(item, Trace):
                normalized.append((item.id or "Trace", item))
            elif isinstance(item, str):
                normalized.append(item)
            else:
                raise TypeError(f"Unsupported input type: {type(item)} (only str or Trace allowed)")

    total = len(normalized)
    for start in range(0, total, max_columns):
        chunk = normalized[start:start + max_columns]
        traces = []

        for src in chunk:
            try:
                if isinstance(src, tuple):
                    label, tr = src
                    traces.append((label, tr))
                else:
                    st = read(src, headonly=True)
                    tr = st[0]
                    label = os.path.basename(src)
                    traces.append((label, tr))
            except Exception as e:
                print(f"Error reading {src}: {e}")

        if not traces:
            print("No valid traces in this chunk.")
            continue

        all_have_event = all(
            hasattr(tr.stats, "geodetic")
            and "otime" in tr.stats.geodetic
            and "event" in tr.stats.geodetic
            for _, tr in traces
        )

        fields = [
            ("File", lambda f, s: f),
            ("Network", lambda f, s: s.network),
            ("Station", lambda f, s: s.station),
            ("Location", lambda f, s: s.location),
            ("Channel", lambda f, s: s.channel),
            ("Start Time", lambda f, s: s.starttime.isoformat()),
            ("End Time", lambda f, s: s.endtime.isoformat()),
            ("Sampling Rate (Hz)", lambda f, s: s.sampling_rate),
            ("Delta (s)", lambda f, s: round(1 / s.sampling_rate, 6)),
            ("Npts", lambda f, s: s.npts),
            ("Picks", lambda f, s: format_picks(getattr(s, "picks", []))),
            ("References", lambda f, s: format_refs(getattr(s, "references", []))),
        ]

        if all_have_event:
            fields.extend([
                ("Origin Time", lambda f, s: UTCDateTime(s.geodetic["otime"]).strftime("%Y-%m-%d %H:%M:%S")),
                ("Event Lat", lambda f, s: s.geodetic["event"][0]),
                ("Event Long", lambda f, s: s.geodetic["event"][1]),
                ("Distance (km)", lambda f, s: fmt2(s.geodetic["geodetic"][0]) if hasattr(s, "geodetic") else "N/A"),
                ("Az (°)", lambda f, s: fmt2(s.geodetic["geodetic"][1]) if hasattr(s, "geodetic") else "N/A"),
                ("Baz (°)", lambda f, s: fmt2(s.geodetic["geodetic"][2]) if hasattr(s, "geodetic") else "N/A"),
                ("Incidence (°)", lambda f, s: fmt2(s.geodetic["geodetic"][3]) if hasattr(s, "geodetic") else "N/A"),
                ("Arrivals", lambda f, s: has_arrivals(s.geodetic.get("arrivals", [])) if hasattr(s, "geodetic") else "None"),
            ])

        for label, accessor in fields:
            row = [label.ljust(20)]
            for fname, tr in traces:
                try:
                    val = accessor(fname, tr.stats)
                except Exception:
                    val = "ERR"
                row.append(format_field(val))
            print(" | ".join(row))

        if start + max_columns < total:
            input("\nPress Enter to continue...\n")


def run_chop_data(stream, chunk_length=3600, min_length=3540, max_interpolation_gap=2, overlap=0, output_dir="./"):

    """
    Chop continuous seismic data into approximately
    one-hour, clock-aligned MiniSEED files.

    Small gaps are interpolated so that each output
    MiniSEED contains one continuous Trace.

    Large gaps cause that hour to be rejected.

    Parameters
    ----------
    stream : obspy.Stream
        Input seismic stream.

    chunk_length: int or float
        Output window length in seconds.

    min_length: int or float
        Minimum amount of REAL recorded data required, in seconds.

    max_interpolation_gap: int or float
        Maximum gap that we allow to interpolate, in seconds.


    overlap : int or float
        Overlap between consecutive windows, in seconds.
        Windows still have length `chunk_length`; consecutive
        windows start every `chunk_length - overlap` seconds.
        Default 0 (no overlap, contiguous windows).

    Returns
    -------
    stream : obspy.Stream
        Merged input stream.
    """

    if not 0 <= overlap < chunk_length:
        raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_length "
                         f"(got overlap={overlap}, chunk_length={chunk_length})")

    os.makedirs(output_dir, exist_ok=True)
    stream.merge(method=1, fill_value=None)

    for tr in stream:
        chop_data(tr, chunk_length=chunk_length, min_length=min_length,
                  max_interpolation_gap=max_interpolation_gap,
                  overlap=overlap, output_dir=output_dir)
    return stream


def chop_data(tr, chunk_length=3600.0, min_length=3540.0, max_interpolation_gap=2.0, overlap=0.0, output_dir="./"):

    """
    Chop one ObsPy Trace into clock-aligned chunks.

    An output chunk is written only when:

    1. It contains at least `min_length` seconds of
       actual recorded data.

    2. Every internal gap is smaller than or equal to
       `max_interpolation_gap`.

    3. After interpolating the small gaps, the output
       consists of one continuous Trace.

    Parameters
    ----------
    tr : obspy.Trace
        Input trace. It may contain masked gaps.

    chunk_length : float
        Output window length in seconds.

    min_length : float
        Minimum amount of real recorded data required
        inside the window.

    max_interpolation_gap : float
        Maximum gap duration, in seconds, that may be
        linearly interpolated.
    """

    step = chunk_length - overlap
    trace_start = tr.stats.starttime
    trace_end = tr.stats.endtime

    # First window starts at the clock hour containing the first sample
    next_start = UTCDateTime(trace_start.year, trace_start.month,
                             trace_start.day, trace_start.hour)

    while next_start <= trace_end:

        # Define this window and advance immediately,
        # so every `continue` below is safe.
        window_start = next_start
        window_end = window_start + chunk_length
        next_start += step

        start = max(window_start, trace_start)
        end = min(window_end - tr.stats.delta, trace_end)
        if start > end:
            continue

        chunk = tr.slice(starttime=start, endtime=end, nearest_sample=False)
        if chunk.stats.npts == 0:
            continue

        chunk_stream = Stream(traces=[chunk]).split()
        if len(chunk_stream) == 0:
            continue

        # Real recorded data (before interpolation)
        available_length = sum(t.stats.npts * t.stats.delta for t in chunk_stream)
        if available_length < min_length:
            print(f"{tr.id} - Skipping {window_start} -- {window_end}: "
                  f"{available_length:.1f} s available < minimum {min_length:.1f} s")
            continue

        positive_gaps = [g[6] for g in chunk_stream.get_gaps() if g[6] > 0]
        largest_gap = max(positive_gaps) if positive_gaps else 0.0
        if largest_gap > max_interpolation_gap:
            print(f"{tr.id} - Skipping {window_start} -- {window_end}: "
                  f"largest gap = {largest_gap:.3f} s > maximum allowed "
                  f"{max_interpolation_gap:.3f} s")
            continue

        chunk_stream.merge(method=1, fill_value="interpolate")
        if len(chunk_stream) != 1:
            print(f"{tr.id} - Skipping {window_start}: could not create one continuous Trace.")
            continue

        continuous_chunk = chunk_stream[0]
        if hasattr(continuous_chunk.data, "mask"):
            print(f"{tr.id} - Skipping {window_start}: masked samples remain after merge.")
            continue

        write_tr_chop(continuous_chunk, hour_start=window_start,
                      available_length=available_length, largest_gap=largest_gap,
                      output_dir=output_dir)


def write_tr_chop(tr, hour_start, available_length=None, largest_gap=None, output_dir="./"):

    """
    Write one continuous Trace to MiniSEED.

    Parameters
    ----------
    tr : obspy.Trace
        Continuous output trace.

    hour_start : UTCDateTime
        Clock-hour start used for the filename.

    available_length : float, optional
        Amount of original real data before interpolation.

    largest_gap : float, optional
        Largest interpolated gap in seconds.
    """

    try:

        # --------------------------------------------------
        # Filename is based on the CLOCK HOUR rather than
        # the actual first sample.
        #
        # Example:
        #
        # NET.STATION.location.CHANNEL.D.YEAR.JULDAY.HOUR.mseed
        # --------------------------------------------------
        base_name = (
            f"{tr.stats.network}."
            f"{tr.stats.station}."
            f"{tr.stats.location}."
            f"{tr.stats.channel}."
            f"D."
            f"{hour_start.year}."
            f"{hour_start.julday:03d}")

        path_output = os.path.join(output_dir, base_name)

        # Check if file exists and append a number if necessary
        counter = 1
        while os.path.exists(path_output):
            path_output = os.path.join(output_dir, f"{base_name}_{counter}")
            counter += 1

        # --------------------------------------------------
        # Useful diagnostic information
        # --------------------------------------------------
        message = f"{tr.id} - Writing "f"{tr.stats.starttime} -- "f"{tr.stats.endtime}"

        if available_length is not None:

            message += f" | real data: " f"{available_length:.1f} s"

        if largest_gap is not None:
            message += f" | largest interpolated gap: "f"{largest_gap:.3f} s"

        message += (f" | output: {path_output}")
        print(message)

        # --------------------------------------------------
        # Write ONE continuous Trace
        # --------------------------------------------------
        tr.write(path_output, format="MSEED")

    except Exception as exc:
        print(f"Exception while writing "f"{tr.id}: {exc}")

@njit(cache=True)
def _adaptive_filter(x, a, mu, lms):
    """
    Per-sample adaptive prediction-error filter.
    a   : [1, A_1..A_p] initial Yule-Walker coefficients
    lms : False -> SAC update  A_k -= mu * x[n] * x[n-k]   (as in wiener.c)
          True  -> LMS update  A_k -= mu * e[n] * x[n-k]   (e = prediction error)
    """
    n = x.size
    p = a.size - 1
    coef = a[1:].copy()
    u = np.zeros(p)                      # [x[n-1], ..., x[n-p]]
    out = np.empty(n)
    for i in range(n):
        xi = x[i]
        e = xi
        for k in range(p):
            e += coef[k] * u[k]
        out[i] = e
        g = mu * (e if lms else xi)
        for k in range(p):
            coef[k] -= g * u[k]
        for k in range(p - 1, 0, -1):
            u[k] = u[k - 1]
        u[0] = xi
    return out

def wiener(trace, window=(0.0, 10.0), ncoeff=30, mu="off", epsilon="off",
           update="sac", inplace=False):

    """
    Design and apply a SAC-style adaptive Wiener (prediction-error) filter.

    Parameters
    ----------
    trace   : obspy.Trace
    window  : (t0, t1) design window. Floats = seconds from trace start
              (SAC "B t0 t1"); UTCDateTime = absolute times.
    ncoeff  : SAC NCOEFF, filter length INCLUDING the leading 1
              (prediction order = ncoeff-1). 2..100. Default 30.
    mu      : "off"/0 -> non-adaptive; "on" -> mu = 1.95 / sum|rho(0..p)|;
              float -> that value.
    epsilon : "off" -> try 0, 1e-5, ..., 1e-2 until stable (SAC default);
              "on" -> single pass with epsilon = 0;
              float -> single pass with that ridge value (relative:
              rho(0) <- rho(0) * (1 + epsilon)).
    update  : adaptive-mode coefficient update (only used when mu != 0):
              "sac" -> exactly as SAC's wiener.c: A_k -= mu * x[n] * x[n-k]
                       (uses the input sample, no feedback from the error);
              "lms" -> standard LMS: A_k -= mu * e[n] * x[n-k]. Results
                       differ from SAC. For "lms", mu="on" is a SAC-style
                       heuristic; a safe LMS step is mu < 2/(p*rho(0)/M).
    inplace : modify the given trace instead of a copy.

    Returns
    -------
    obspy.Trace with the residual (whitened) signal. Design info is stored in
    tr.stats.wiener = {"epsilon", "stable", "mu", "ncoeff"}.
    """

    MAX_NCOEFF = 100  # SAC limit (fixed-size arrays in the C code)
    KAPPA_LIMIT = 0.999  # SAC stability threshold on reflection coefficients
    EPS_SEQUENCE = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)  # tried when EPSILON is OFF

    from scipy.signal import lfilter

    def autocorrelation(x, start, wlen, nlags):
        """Unnormalised autocorrelation rho[0..nlags-1] inside x[start:start+wlen]."""
        seg = x[start:start + wlen]
        return np.array([np.dot(seg[:len(seg) - k], seg[k:]) for k in range(nlags)])

    def levinson(r):
        """
        Levinson-Durbin as in SAC levin.c.
        r : autocorrelation lags 0..p
        Returns a = [1, A_1..A_p] (prediction-error filter) and
        reflection coefficients (SAC sign convention, only |.| is used).
        """
        p = len(r) - 1
        a = np.zeros(p + 1)
        refl = np.zeros(p)
        a[0] = 1.0
        a[1] = -r[1] / r[0]
        refl[0] = a[1]
        for L in range(2, p + 1):
            j = np.arange(1, L)
            num = r[L] + np.dot(a[j], r[L - j])
            den = r[0] + np.dot(a[j], r[j])
            k = -num / den
            refl[L - 1] = k
            a[1:L] = a[1:L] + k * a[L - j]  # RHS evaluated before assignment
            a[L] = k
        return a, refl



    if not 2 <= ncoeff <= MAX_NCOEFF:
        raise ValueError(f"ncoeff must be between 2 and {MAX_NCOEFF}")

    tr = trace if inplace else trace.copy()
    x = np.asarray(tr.data, dtype=np.float64)
    n = x.size
    dt = tr.stats.delta
    p = ncoeff - 1

    # --- design window -> sample indices (SAC getatw: offset + length) ----
    t0, t1 = window
    if isinstance(t0, UTCDateTime):
        t0 = t0 - tr.stats.starttime
    if isinstance(t1, UTCDateTime):
        t1 = t1 - tr.stats.starttime
    if t1 <= t0 or t1 < 0 or t0 > (n - 1) * dt:
        raise ValueError("design window is outside the trace or empty")
    start = max(int(round(t0 / dt)), 0)
    stop = min(int(round(t1 / dt)), n - 1)
    wlen = stop - start + 1
    if wlen <= ncoeff:
        raise ValueError("design window too short for this ncoeff")
    if t0 < 0 or t1 > (n - 1) * dt:
        warnings.warn("design window partially outside the trace; clipped")

    # --- autocorrelation, then ridge + Levinson with epsilon search ------
    rho = autocorrelation(x, start, wlen, ncoeff)
    rho0 = rho[0]
    if rho0 == 0.0:
        raise ValueError("zero energy in design window")

    if isinstance(epsilon, str):
        key = epsilon.lower()
        if key == "off":
            eps_list = EPS_SEQUENCE
        elif key == "on":
            eps_list = (0.0,)
        else:
            raise ValueError("epsilon must be 'on', 'off' or a number")
    else:
        eps_list = (float(epsilon),)

    for eps in eps_list:
        r = rho.copy()
        r[0] = rho0 * (1.0 + eps)
        a, refl = levinson(r)
        stable = bool(np.all(np.abs(refl) <= KAPPA_LIMIT))
        if stable:
            break
        if len(eps_list) > 1 and eps != eps_list[-1]:
            warnings.warn(f"wiener: unstable Levinson recursion, "
                          f"increasing epsilon beyond {eps:g}")
    if not stable:
        warnings.warn("wiener: filter still unstable with the last epsilon "
                      "(SAC also applies it, with a warning)")

    # --- mu ---------------------------------------------------------------
    if isinstance(mu, str):
        key = mu.lower()
        if key == "off":
            mu_val = 0.0
        elif key == "on":
            mu_val = float(abs(1.95 / np.sum(np.abs(r))))   # regularised rho, as SAC
        else:
            raise ValueError("mu must be 'on', 'off' or a number")
    else:
        mu_val = float(mu)

    # --- apply to the whole trace (zero initial buffer) -------------------
    if update not in ("sac", "lms"):
        raise ValueError("update must be 'sac' or 'lms'")
    if mu_val == 0.0:
        out = lfilter(a, [1.0], x)
    else:
        out = _adaptive_filter(x, a, mu_val, update == "lms")

    tr.data = out
    tr.stats.wiener = {"epsilon": eps, "stable": stable,
                       "mu": mu_val, "ncoeff": ncoeff,
                       "update": update}
    return tr

def _peterson_psd_db(freqs, noise_level=0.5):
    """
    Acceleration PSD (dB re 1 (m/s^2)^2/Hz) at `freqs`, linearly interpolated (in dB)
    between Peterson's NLNM (noise_level=0) and NHNM (noise_level=1).
    Interpolation is done in log10(period); outside the models' 0.1-1e5 s range the
    end values are held constant (same behaviour as sacnoise.c).
    """
    from obspy.signal.spectral_estimation import get_nlnm, get_nhnm

    log_per = np.log10(1.0 / np.asarray(freqs, dtype=float))

    def _interp(model):
        per, db = model()
        order = np.argsort(per)  # ObsPy returns periods in decreasing order
        return np.interp(log_per, np.log10(per[order]), db[order])

    db_low = _interp(get_nlnm)
    db_high = _interp(get_nhnm)
    return (1.0 - noise_level) * db_low + noise_level * db_high


def add_seismic_noise(trace, inventory=None, noise_level=0.5, units="counts", seed=None,
                      return_noise=False):
    """
    Add realistic seismic background noise to a trace, following Peterson's (1993)
    New Low / New High Noise Models (Python port of R. Herrmann's sacnoise.c).

    Recipe
    ------
    1. Gaussian white noise, unit variance, same length/sampling as the trace.
    2. Its spectrum is shaped so that the one-sided PSD equals the Peterson model
       (in acceleration, (m/s^2)^2/Hz):  |X(f)| = |W(f)| * sqrt(P(f) / (2*dt)).
       The level is set by `noise_level`, interpolated in dB between NLNM and NHNM.
    3. The acceleration noise is converted to the units of the trace:
         - "counts": multiplied by the instrument response (output="ACC") from
           `inventory`, i.e. noise as the real sensor + digitizer would record it.
         - "ACC" / "VEL" / "DISP": spectral integration (divide by (i*2*pi*f)^n).
    4. Added to the trace.

    Parameters
    ----------
    trace : obspy.Trace
        Trace to contaminate (modified in place, like add_frequency_domain_noise).
    inventory : obspy.Inventory
        Station metadata. Mandatory when units="counts" (response must exist for
        trace.id at trace.stats.starttime).
    noise_level : float
        0 -> NLNM, 0.5 -> mid-noise model, 1 -> NHNM. Values outside [0, 1]
        extrapolate in dB (e.g. 1.2 = above the high-noise model).
    units : str
        Units of the trace data: "counts" (raw, default), "ACC" (m/s^2),
        "VEL" (m/s) or "DISP" (m).
    seed : int or None
        Random seed for reproducibility.
    return_noise : bool
        If True, return (trace, noise_trace) so the added noise can be inspected.

    Returns
    -------
    obspy.Trace, or (obspy.Trace, obspy.Trace) if return_noise=True

    Notes
    -----
    The models are defined for periods 0.1-100000 s. For sampling rates above 20 sps,
    frequencies above 10 Hz take the model value at 0.1 s (flat extension).
    """
    units_key = str(units).upper()
    if units_key not in ("COUNTS", "ACC", "VEL", "DISP"):
        raise ValueError(f"units must be 'counts', 'ACC', 'VEL' or 'DISP', got '{units}'")

    npts = trace.stats.npts
    dt = trace.stats.delta
    if npts < 2:
        raise ValueError(f"Trace {trace.id} is too short to add noise")

    freqs = np.fft.rfftfreq(npts, d=dt)
    f = freqs[1:]  # skip DC

    # 1-2) white Gaussian noise shaped to the Peterson acceleration PSD
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(npts))
    psd = 10.0 ** (_peterson_psd_db(f, noise_level) / 10.0)
    spec[1:] *= np.sqrt(psd / (2.0 * dt))
    spec[0] = 0.0

    # 3) acceleration -> trace units
    if units_key == "COUNTS":
        if inventory is None:
            raise ValueError("add_seismic_noise: an inventory is required to add noise to raw counts")
        try:
            resp = inventory.get_response(trace.id, trace.stats.starttime)
        except Exception as e:
            raise ValueError(f"add_seismic_noise: no response for {trace.id} "
                             f"at {trace.stats.starttime}: {e}")
        # counts per (m/s^2)
        spec[1:] *= resp.get_evalresp_response_for_frequencies(f, output="ACC")
    elif units_key in ("VEL", "DISP"):
        order = 1 if units_key == "VEL" else 2
        spec[1:] /= (1j * 2.0 * np.pi * f) ** order

    noise = np.fft.irfft(spec, n=npts)

    # 4) add to the trace
    trace.data = trace.data.astype(np.float64) + noise
    trace.stats.processing = list(getattr(trace.stats, "processing", [])) + [
        f"surfquake: add_seismic_noise(noise_level={noise_level}, units={units}, seed={seed})"]

    if return_noise:
        noise_tr = Trace(data=noise, header=trace.stats.copy())
        noise_tr.stats.processing = []
        return trace, noise_tr
    return trace

