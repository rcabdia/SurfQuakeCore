#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dop.py — Degree Of Polarization (DOP) core for SurfQuakeCore
=============================================================

Port of the polarization part of DOP-E v1.2 (Fortran, M. Schimmel, 2019).
The time-frequency representation (S-transform, port of `st_4ward`) lives in
surfquakecore.data_processing.wavelet (stransform / istransform / gauss_dft_spectra).

Used by:
  * polarization.dop_filter.dop_filter_stream   -> stream process `dop_filter`
  * polarization.ellipticity.Ellipticity        -> command `surfquake ellipticity`

    Please cite   : Schimmel & Gallart (BSSA, 2004)          DOP filter
                    Schimmel et al. (G-cubed, 2011)
                    Berbellini, Schimmel, Ferreira & Morelli (GJI, 2018)   DOP-E (H/V)

For every (time, centre frequency):
  1. average 2*nflen+1 neighbouring frequency bins (spectra, or the spectral matrix
     if `ave`), build the 3x3 Hermitian matrix C_ij = <X_i X_j*>, take the
     eigenvector of the largest eigenvalue;
  2. `state_rot`: rotate it by the phase that maximises its real part -> semi-major
     axis a, semi-minor axis b, planarity p = a x b / |a x b|, linearity 1 - |b|/|a|;
  3. DOP in a moving window of `wlen` samples (pi-ambiguity-safe mean vector, then
     (mean |proj|^pow)^pow, as in the Fortran) for a (linear) and for p (elliptical).

DOP window (see dop_window_lengths)
  wlen = 'auto' (default): wlen(f) = wfac * cycle / (f * dt) samples, i.e. a fixed fraction
         of the S-transform window (2 sigma = cycle periods). The DOP then tests the same
         number of independent polarization estimates (~ 2*wfac) at every frequency and for
         any cycle. wfac = 0.5 -> 1.5 periods with cycle = 3. nocyc/mocyc (fixed Gaussian of
         2 sigma = nocyc s): wlen = wfac * nocyc / dt. Odd, >= 3 samples.
  wlen = <int>  : legacy fixed window in samples (DOP-E / Fortran default 7).
  wlenf > 0     : legacy frequency-dependent window wlen = nint(wlenf * f2 / f); it overrides
                  wlen (auto or numeric), as in the Fortran.

Component order of the analysis arrays: index 0 = vertical (Z), 1 and 2 = horizontals
(N, E, or R, T). Rotated streams (Z/R/T, L/Q/T) are accepted: see three_component_groups and
analysis_frame.

Deviations from the Fortran (deliberate, none change normal results)
  * float64 / complex128 instead of single precision.
  * A bad state vector (minor > major, not perpendicular) does not `stop`: the point
    gets DOP = 0 and is counted (strict=True raises instead).
  * pow default is 4 (the usage text); the Fortran source default 0 makes every DOP = 1.
  * zdeg / wdeg >= 90 disable the angular filters (the usage text).
  * nocyc branch: fnyq = 0.5/dt (uninitialised in the Fortran) and log10 grid.
"""
from __future__ import annotations

import math
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from obspy import Stream

TWOPI = 2.0 * math.pi
DOP_MODES = ("rayleigh", "elliptical", "linear")
# component systems accepted per 3-component sensor, in order of preference
COMPONENT_SYSTEMS = ("ZNE", "ZRT", "LQT")
WLEN_AUTO = "auto"
WLEN_MIN_AUTO = 3


def parse_wlen(wlen):
    """'auto' (any case) or a positive integer number of samples (also given as a string)."""
    if wlen is None:
        return WLEN_AUTO
    if isinstance(wlen, str):
        s = wlen.strip().lower()
        if s in ("", WLEN_AUTO, "none"):
            return WLEN_AUTO
        try:
            wlen = float(s)
        except ValueError:
            raise ValueError(f"wlen must be 'auto' or a number of samples, got {wlen!r}")
    if isinstance(wlen, bool) or not float(wlen).is_integer() or wlen < 1:
        raise ValueError(f"wlen must be 'auto' or an integer >= 1, got {wlen!r}")
    return int(wlen)


def _nint(x):
    """Fortran NINT (round half away from zero), scalar or array."""
    x = np.asarray(x, dtype=float)
    r = np.sign(x) * np.floor(np.abs(x) + 0.5)
    return int(r) if r.ndim == 0 else r.astype(int)


# =============================================================================
# 1.  THREE-COMPONENT GROUPS  (SurfQuake standardisation / rotation)
# =============================================================================
class ComponentGroup(tuple):
    """
    One 3-component sensor: a tuple of 3 Traces in the order of `system`, plus the system.

    system : 'ZNE' (vertical, north, east), 'ZRT' (vertical, radial, transverse) or
             'LQT' (ray direction, SV, SH). Unpacks like the old (Z, N, E) tuples:
             ``a, b, c = group``.
    """

    def __new__(cls, traces, system):
        obj = super().__new__(cls, tuple(traces))
        obj.system = system
        return obj

    def __getnewargs__(self):                     # keep `system` through copy / pickle
        return tuple(self), self.system

    @property
    def id(self):
        return self[0].id[:-1]

    def data(self):
        """(3, nsamp) float array in the order of `system`."""
        return np.vstack([np.asarray(tr.data, float) for tr in self])

    def header_angles(self):
        """(back_azimuth, inclination) [deg] from the headers (None when not available)."""
        from surfquakecore.data_processing.seismicUtils import SeismicUtils
        baz = inc = None
        for tr in self:
            b, i = SeismicUtils.get_header_angles(tr)
            baz = b if baz is None else baz
            inc = i if inc is None else inc
        return baz, inc


def three_component_groups(stream: Stream, inventory=None, verbose: bool = False):
    """
    Split a Stream into 3-component sensors: Z/N/E, Z/R/T or L/Q/T.

    Sensors with seismometer axes (Z/N/E, Z/1/2, Z/Y/X ...) are standardised as before:
    inventory -> oriented to true Z/N/E with the azimuth/dip of each channel
    (SeismicUtils.rotate_to_zne_with_inventory); without it 1/2/Y/X are only renamed to N/E
    (SeismicUtils.standardize_to_NE_components).

    Already rotated sensors (Z/R/T after NE->RT, L/Q/T after ZNE->LQT) are kept as they are,
    with their own channel codes. If a sensor holds more than one complete system the
    preference is Z/N/E, then Z/R/T, then L/Q/T; the rest goes to `others`.

    Returns
    -------
    groups : list of ComponentGroup (3 Traces: same delta, start time and length, + .system)
    others : Stream with the traces that do not belong to a complete group
    """
    from surfquakecore.data_processing.seismicUtils import SeismicUtils

    st = stream.copy()
    rotated = Stream([tr for tr in st if tr.stats.channel[-1:].upper() in "RTLQ"])
    raw = Stream([tr for tr in st if tr.stats.channel[-1:].upper() not in "RTLQ"])
    if len(raw):
        if inventory is not None:
            raw, _, _ = SeismicUtils.rotate_to_zne_with_inventory(raw, inventory, verbose=verbose)
        raw = SeismicUtils.standardize_to_NE_components(raw, verbose=verbose, auto_trim=True)

    by_sensor = defaultdict(list)
    for tr in raw + rotated:
        s = tr.stats
        by_sensor[(s.network, s.station, s.location, s.channel[:2])].append(tr)

    groups, others = [], Stream()
    for key, traces in by_sensor.items():
        name = f"{'.'.join(key)}?"
        count = defaultdict(int)
        for tr in traces:
            count[tr.stats.channel[-1].upper()] += 1
        system = next((s for s in COMPONENT_SYSTEMS if all(count[c] == 1 for c in s)), None)
        if system is None:
            others += Stream(traces)
            if verbose:
                print(f"[WARN] {name}: not a Z/N/E, Z/R/T or L/Q/T group "
                      f"({sorted(tr.stats.channel for tr in traces)}), skipped")
            continue
        comp = {tr.stats.channel[-1].upper(): tr for tr in traces}
        sel = [comp[c] for c in system]
        rest = [tr for tr in traces if not any(tr is s for s in sel)]
        if rest:
            others += Stream(rest)
            if verbose:
                print(f"[WARN] {name}: using {'/'.join(system)}; "
                      f"{', '.join(tr.stats.channel for tr in rest)} left unchanged")

        dt = sel[0].stats.delta
        if any(abs(tr.stats.delta - dt) > 1e-4 * dt for tr in sel[1:]):
            others += Stream(sel)
            print(f"[WARN] {name}: different sampling rates, skipped")
            continue
        t0 = max(tr.stats.starttime for tr in sel)
        t1 = min(tr.stats.endtime for tr in sel)
        if t1 <= t0:
            others += Stream(sel)
            print(f"[WARN] {name}: no common time window, skipped")
            continue
        if any(tr.stats.starttime != t0 or tr.stats.endtime != t1 for tr in sel):
            sel = [tr.copy().trim(t0, t1) for tr in sel]
        if any(abs(tr.stats.starttime - sel[0].stats.starttime) >= dt / 10.0 for tr in sel[1:]):
            others += Stream(sel)
            print(f"[WARN] {name}: start times differ by a fraction of a sample, skipped")
            continue
        ns = min(tr.stats.npts for tr in sel)
        for tr in sel:
            tr.data = np.asarray(tr.data[:ns], dtype=float)
        groups.append(ComponentGroup(sel, system))
    return groups, others


def analysis_frame(data, system, baz=None, inc=None, need_vertical=False, geographic=False):
    """
    Components on which the polarization is analysed: (vertical, h1, h2).

    The elliptical and linear DOP only use the angles between polarization vectors, so they
    do not change with any rotation of the three components. What changes is:
      * the rayleigh mode (DOP-E) and the H/V need the true vertical as component 0
        (need_vertical): L/Q/T is rotated back to Z/R/T with the inclination of the header;
      * the azimuth of the plane of motion is geographic only in Z/N/E (geographic): Z/R/T
        (and L/Q/T) are rotated back to Z/N/E when the back-azimuth is in the header,
        otherwise the azimuth is measured from the radial direction.

    data : (3, nsamp) in the order of `system`
    returns (sigs (3, nsamp), frame) with frame 'ZNE', 'ZRT' or 'LQT' (component order of sigs)
    """
    from obspy.signal.rotate import rotate_lqt_zne, rotate_ne_rt, rotate_rt_ne

    data = np.asarray(data, float)
    if system == "ZNE":
        return data, "ZNE"
    if system == "ZRT":
        if geographic and baz is not None:
            n, e = rotate_rt_ne(data[1], data[2], baz)
            return np.vstack([data[0], n, e]), "ZNE"
        return data, "ZRT"
    if system == "LQT":
        if not (need_vertical or geographic):
            return data, "LQT"
        if inc is None:
            raise ValueError("L/Q/T components: the inclination is needed to recover the vertical "
                             "(stats.inclination or stats.geodetic); rotate to Z/R/T or Z/N/E "
                             "instead, or use mode elliptical / linear")
        z, n, e = rotate_lqt_zne(data[0], data[1], data[2], 0.0 if baz is None else baz, inc)
        if geographic and baz is not None:
            return np.vstack([z, n, e]), "ZNE"
        r, t = rotate_ne_rt(n, e, 0.0 if baz is None else baz)
        return np.vstack([z, r, t]), "ZRT"
    raise ValueError(f"unknown component system {system!r}")


# =============================================================================
# 2.  FREQUENCY GRID  (identical logic to the Fortran)
# =============================================================================
def frequency_grid(nsamp: int, dt: float, f1: float, f2: float, nfreq: int = 50,
                   flog: bool = False, use_cycle: bool = True) -> dict:
    """
    Centre frequencies of DOP-E, snapped to the natural bins df = 1/(nfft*dt).
    The number of frequencies may change (as in the Fortran).

    returns dict(nfft, df, f1, f2, nfreq, dfstep, fcents, kcs)
    """
    from surfquakecore.data_processing.wavelet import stransform_nfft

    fnyq = 0.5 / dt
    f2 = min(f2, fnyq)
    nfft = stransform_nfft(nsamp) if use_cycle else nsamp
    df = 1.0 / (nfft * dt)
    f1 = _nint(f1 / df) * df
    f2 = _nint(f2 / df) * df
    if not flog:
        dfstep = (f2 - f1) / float(nfreq - 1) if nfreq > 1 else df
        dfstep = max(dfstep, df)
        dfstep = _nint(dfstep / df) * df
        nfreq = int((f2 - f1) / dfstep) + 2
        f2 = (nfreq - 1) * dfstep + f1
        fcents = f1 + np.arange(nfreq) * dfstep
    else:
        if f1 <= 0:
            raise ValueError("flog needs f1 > 0.")
        nnfreq = _nint(f2 / df) - _nint(f1 / df) + 1
        if nfreq > nnfreq:
            nfreq = _nint(nnfreq / 4.0)
            warnings.warn(f"change number of freqs to {nfreq}")
        dflog = (math.log10(f2) - math.log10(f1)) / (nfreq - 1)
        fc = 10.0 ** (math.log10(f1) + np.arange(nfreq) * dflog)
        fcents = _nint(fc / df) * df
        dfstep = 0.0
    if f2 > fnyq * (1 + 1e-9):
        raise ValueError(f"f2 ({f2:.5g}) > Nyquist ({fnyq:.5g}) after the DOP-E frequency-grid "
                         f"adjustment; lower f2 or nfreq.")
    return dict(nfft=nfft, df=df, f1=f1, f2=f2, nfreq=nfreq, dfstep=dfstep,
                fcents=fcents, kcs=_nint(fcents / df))


# =============================================================================
# 3.  POLARIZATION ATTRIBUTES  (eigen-decomposition, state_rot, crosspn)
# =============================================================================
def _spectral_matrix(S, lave, denom):
    """S: (3, nsamp, nv) complex -> (nsamp,3,3) Hermitian matrix (c_ij = X_i conj(X_j))."""
    if lave:
        return np.einsum("itv,jtv->tij", S, np.conj(S)) / denom
    m = S.sum(-1) / denom
    return np.einsum("it,jt->tij", m, np.conj(m))


def _state_rot(V):
    """
    Port of `state_rot`.  V: (n,3) complex eigenvector (Z,N,E).
    returns r1 (semi-major unit), r2 (semi-minor unit), amp1, amp2, bad(bool n)
    """
    reg = 1e-7                                                  # v1.1: stability for circular
    ca = 0.5 * (V ** 2).sum(-1)
    cb = 0.5 * V.sum(-1) ** 2
    ca = ca + reg * cb
    pp = 0.5 * np.arctan2(ca.imag, ca.real)
    R = np.exp(-1j * pp)[:, None] * V
    A, B = R.real.copy(), R.imag.copy()
    a, b = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    swap = b > a
    bad = swap & (b > 1.02 * a)                                 # Fortran: 'minor > major'
    A, B = np.where(swap[:, None], B, A), np.where(swap[:, None], A, B)
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    bad |= np.abs(np.einsum("ni,ni->n", A, B)) > 0.01           # Fortran: 'not perpendicular'
    r1 = A / np.where(a > 0, a, 1.0)[:, None]
    r2 = np.where((b > 0)[:, None], B / np.where(b > 0, b, 1.0)[:, None], 0.0)
    return r1, r2, a, b, bad


def _crosspn(x, y):
    """Port of `crosspn`: z = (x cross y)/|x cross y|, fallback 1e-7 (each component)."""
    z = np.cross(x, y)
    dd = np.linalg.norm(z, axis=1)
    ok = dd > 1e-7
    return np.where(ok[:, None], z / np.where(ok, dd, 1.0)[:, None], 1e-7)


# =============================================================================
# 4.  MOVING-WINDOW DOP  (mean_pi, mov_proj_mean, movmean/movmedian)
# =============================================================================
def _win_indices(i0, i1, n, na):
    """Centred, clipped windows [i-na, i+na] for centres i0..i1-1. -> idx (m,W), valid (m,W)."""
    c = np.arange(i0, i1)[:, None]
    idx = c - na + np.arange(2 * na + 1)[None, :]
    valid = (idx >= 0) & (idx < n)
    return np.clip(idx, 0, n - 1), valid


def _mean_pi(R, idx, valid):
    """
    Port of `mean_pi` for many windows at once.  R:(n,3)  idx,valid:(m,W)
    Flip vectors with negative dot product against the running mean (start: first
    vector of the window), at most 4 passes, stop when a pass flips nothing.
    """
    first = idx[np.arange(len(idx)), valid.argmax(1)]
    r = R[first].copy()
    Z = R[idx] * valid[..., None]
    cnt = valid.sum(1).astype(float)
    done = np.zeros(len(idx), bool)
    for _ in range(4):
        flip = (np.einsum("mwc,mc->mw", Z, r) < 0.0) & valid
        act = ~done
        Z = np.where((flip & act[:, None])[..., None], -Z, Z)
        mean = Z.sum(1) / cnt[:, None]
        r = np.where(act[:, None], mean, r)
        done |= ~flip.any(1)
    return r


def _mov_proj_mean(R, wlen, pw, block=2048):
    """
    Port of `mov_proj_mean`.  R:(n,3) unit vectors known up to sign.
    out_i = ( mean_window |r_hat_i . R_j|**pw ) ** pw        (Fortran: ddum**pow)
    """
    n = len(R)
    na = int((wlen - 1) / 2)
    out = np.zeros(n)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        idx, valid = _win_indices(i0, i1, n, na)
        d = _mean_pi(R, idx, valid)
        dd = np.linalg.norm(d, axis=1)
        d = d / np.where(dd > 0, dd, 1e-7)[:, None]
        proj = np.abs(np.einsum("mwc,mc->mw", R[idx], d))
        out[i0:i1] = (((proj ** pw) * valid).sum(1) / valid.sum(1)) ** pw
    return out


def _movmean(x, wlen, use_median=False, block=4096):
    """Port of `movmean` / `movmedian` (centred, clipped windows)."""
    n = len(x)
    na = int((wlen - 1) / 2)
    out = np.zeros(n)
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        idx, valid = _win_indices(i0, i1, n, na)
        v = x[idx]
        if use_median:
            out[i0:i1] = np.nanmedian(np.where(valid, v, np.nan), axis=1)
        else:
            out[i0:i1] = (v * valid).sum(1) / valid.sum(1)
    return out


# =============================================================================
# 5.  ONE CENTRE FREQUENCY:  spectra -> attributes -> DOP
# =============================================================================
@dataclass
class DopSettings:
    """Parameters shared by the DOP filter and DOP-E (names follow the Fortran)."""
    cycle: float = 3.0          # periods inside the 2-sigma Gaussian width (S-transform)
    nocyc: float = 0.0          # 2*std of a frequency-independent Gaussian [s] (alternative)
    mocyc: float = 0.0          # same in samples: nocyc = (mocyc-1)*dt
    wlen: object = WLEN_AUTO    # DOP window: 'auto' (wfac*cycle/(f*dt)) or [samples]
    wfac: float = 0.5           # 'auto': window = wfac x the S-transform window (2 sigma)
    wlenf: float = 0.0          # legacy frequency-dependent window: wlen = nint(wlenf*f2/f)
    pw: float = 4.0             # power of the projection
    nflen: int = 2              # 2*nflen+1 frequency bins averaged
    ave: bool = False           # average the spectral matrix instead of the spectra
    med: bool = False           # median instead of mean when smoothing the linearity
    mode: str = "rayleigh"      # rayleigh | elliptical | linear
    ell: float = 1.0            # keep points with linearity < ell
    zdeg: float = 15.0          # plane vs vertical [deg]   (>= 90 disables, rayleigh only)
    wdeg: float = 15.0          # semi-major vs horiz/vert [deg] (>= 90 disables, rayleigh only)
    BB: float = 10.0            # vertical scale factor ("ABVersion", rayleigh)
    strict: bool = False

    def resolve(self, dt):
        """nocyc/mocyc override cycle (as in the Fortran)."""
        if self.mode not in DOP_MODES:
            raise ValueError(f"mode must be one of {', '.join(DOP_MODES)}")
        self.wlen = parse_wlen(self.wlen)
        if self.wlen == WLEN_AUTO and not self.wlenf > 0 and not self.wfac > 0:
            raise ValueError("wlen = 'auto' needs wfac > 0")
        if self.wlenf < 0:
            raise ValueError("wlenf must be >= 0 (0 = off)")
        if self.mocyc != 0.0:
            self.nocyc, self.cycle = (self.mocyc - 1.0) * dt, 0.0
        elif self.nocyc > 0.0:
            self.cycle = 0.0
        return self.cycle > 0.01

    def angles(self):
        """zdeg/wdeg rescaled for the BB-amplified vertical. -> z_on, zrad, w_on, wrad, wrad2"""
        z_on, w_on = self.zdeg < 90.0, self.wdeg < 90.0
        zd = math.degrees(math.atan(math.tan(math.radians(self.zdeg)) / self.BB)) if z_on else 90.0
        wd = math.degrees(math.atan(math.tan(math.radians(self.wdeg)) / self.BB)) if w_on else 90.0
        return z_on, math.radians(zd), w_on, math.radians(wd), TWOPI / 4.0 - math.radians(wd)


def dop_window_lengths(fcents, dt, f2, cfg: DopSettings):
    """
    DOP window [samples] at every centre frequency, for a resolved DopSettings.

      wlenf > 0     : nint(wlenf * f2 / f)                          (legacy, DOP-E)
      wlen = 'auto' : wfac * cycle / (f * dt)  or  wfac * nocyc / dt   (odd, >= 3)
      wlen = <int>  : wlen at every frequency                       (legacy, DOP-E)

    returns (int array (nfreq,), description)
    """
    fcents = np.asarray(fcents, float)
    if cfg.wlenf:
        return _nint(float(cfg.wlenf) * f2 / fcents).reshape(-1), f"wlenf={cfg.wlenf:g}"
    if cfg.wlen == WLEN_AUTO:
        if cfg.cycle > 0.01:
            x = cfg.wfac * cfg.cycle / (fcents * dt)
            what = f"auto: {cfg.wfac:g} x cycle ({cfg.cycle:g}) periods"
        else:
            x = np.full(fcents.shape, cfg.wfac * cfg.nocyc / dt)
            what = f"auto: {cfg.wfac:g} x nocyc ({cfg.nocyc:g} s)"
        wl = 2 * _nint((np.asarray(x, float) - 1.0) / 2.0).reshape(-1) + 1     # nearest odd
        return np.maximum(wl, WLEN_MIN_AUTO), what
    return np.full(fcents.shape, int(cfg.wlen)), f"wlen={int(cfg.wlen)}"


def dop_one_frequency(S, denom, wl, cfg: DopSettings, angles):
    """
    S : (3, nsamp, nv) complex spectra of the 2*nflen+1 (valid) bins around one centre
        frequency, vertical already multiplied by BB.

    returns dict(a, b, p, lin, lin_s, dop, n_bad)
        dop is the DOP of `cfg.mode`:
          rayleigh   : DOP(p) * cos(asin(p_Z))**8 with the zdeg/wdeg filters (DOP-E)
          elliptical : DOP(p)          (any elliptical motion, any plane)
          linear     : DOP(a)          (stable semi-major axis: body waves)
    """
    M = _spectral_matrix(S, cfg.ave, denom)
    _, vec = np.linalg.eigh(M)                                  # ascending eigenvalues
    r1, r2, am, bm, bad = _state_rot(vec[:, :, 2])
    if bad.any() and cfg.strict:
        raise RuntimeError("Problem with state vector (minor > major / not perpendicular).")
    pl = _crosspn(r1, r2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lin = 1.0 - bm / am
    lin = np.where(bad, 1.0, lin)
    lin_s = _movmean(lin, wl, use_median=cfg.med)

    if cfg.mode == "linear":
        rrr = _mov_proj_mean(r1, wl, cfg.pw)
    else:
        rrr = _mov_proj_mean(pl, wl, cfg.pw)
        if cfg.mode == "rayleigh":
            z_on, zrad, w_on, wrad, wrad2 = angles
            pz = np.clip(pl[:, 0], -1.0, 1.0)
            rrr = rrr * np.cos(np.arcsin(pz)) ** 8
            if z_on:
                rrr = np.where(np.abs(np.arcsin(pz)) > zrad, 0.0, rrr)
            if w_on:
                aaa2 = np.abs(np.arcsin(np.clip(r1[:, 0], -1.0, 1.0)))
                rrr = np.where((lin > 0.05) & (aaa2 > wrad) & (aaa2 < wrad2), 0.0, rrr)
    rrr = np.where(lin < cfg.ell, rrr, 0.0)
    rrr = np.where(bad, 0.0, rrr)
    # Fortran: anything outside [0,1] -> 0. A 1e-6 tolerance keeps perfectly polarised
    # points (1.0000001 from rounding) as DOP = 1.
    rrr = np.where((rrr > 1.0) & (rrr <= 1.0 + 1e-6), 1.0, rrr)
    dop = np.where((rrr >= 0.0) & (rrr <= 1.0), rrr, 0.0)       # NaN -> 0
    return dict(a=r1, b=r2, p=pl, lin=lin, lin_s=lin_s, dop=dop, n_bad=int(bad.sum()))


def dop_scan(sigs, dt, f1, f2, nfreq, flog, cfg: DopSettings, nsamp=None,
             keep_vectors=True, verbose=False):
    """
    Loop over the DOP-E centre frequencies.

    sigs : (3, nsamp) real Z, N, E (NOT scaled; BB is applied here for the polarization).
    Returns (grid, results, cfg): results is a dict of (nsamp, nfreq[,3]) arrays
        dop, lin, lin_s and (if keep_vectors) a, b, p ; plus n_bad and wlen (nfreq,), the DOP
        window [samples] used at every centre frequency.
    cfg is the resolved copy of the settings (cycle/nocyc, BB) actually used.
    """
    from surfquakecore.data_processing.wavelet import stransform, st_spectrum, gauss_dft_spectra

    sigs = np.asarray(sigs, float)
    nsamp = sigs.shape[1] if not nsamp else min(nsamp, sigs.shape[1])
    if nsamp < 50:
        raise ValueError("nsamp < 50 (hard-coded stop in the Fortran).")
    sigs = sigs[:, :nsamp]
    cfg = replace(cfg)                                          # local copy (resolve() edits it)
    use_cycle = cfg.resolve(dt)
    if cfg.mode != "rayleigh":
        cfg.BB = 1.0                                            # "ABVersion" only for DOP-E
    angles = cfg.angles()
    scaled = sigs * np.array([cfg.BB, 1.0, 1.0])[:, None]

    grid = frequency_grid(nsamp, dt, f1, f2, nfreq, flog, use_cycle)
    nfft, df, fcents, kcs = grid["nfft"], grid["df"], grid["fcents"], grid["kcs"]
    nfreq = grid["nfreq"]
    nflen = cfg.nflen
    nflen2 = 2 * nflen + 1
    wlens, wlen_txt = dop_window_lengths(fcents, dt, grid["f2"], cfg)

    if verbose:
        print(f"DOP: nsamp={nsamp} dt={dt:g} df={df:.6g} f1={grid['f1']:.5g} f2={grid['f2']:.5g} "
              f"nfreq={nfreq} step={grid['dfstep']:.5g} nflen2={nflen2} mode={cfg.mode} "
              f"{'cycle=%g' % cfg.cycle if use_cycle else 'nocyc=%g' % cfg.nocyc} pow={cfg.pw:g}")
        print(f"DOP window ({wlen_txt}): {int(wlens.min())}-{int(wlens.max())} samples = "
              f"{wlens.min() * dt:g}-{wlens.max() * dt:g} s")

    shp = (nsamp, nfreq)
    res = dict(dop=np.zeros(shp), lin=np.zeros(shp), lin_s=np.zeros(shp), n_bad=0,
               wlen=np.asarray(wlens, int))
    if keep_vectors:
        for key in ("a", "b", "p"):
            res[key] = np.zeros(shp + (3,))

    if use_cycle:
        X = st_spectrum(scaled, dt, nfft)
    else:
        all_f = np.concatenate([fc_ - (np.arange(1, nflen2 + 1) - 1 - nflen) * df for fc_ in fcents])
        SG = gauss_dft_spectra(scaled, dt, cfg.nocyc / 2.0, all_f, 0.1, cfg.mocyc)

    cache = {}
    for jf in range(nfreq):
        kc = int(kcs[jf])
        ks = np.arange(kc + nflen, kc - nflen - 1, -1)          # nnf = 1..nflen2
        valid = (ks >= 0) & (ks <= nfft // 2 - 1)
        if use_cycle:
            need = [int(k) for k in ks[valid] if int(k) not in cache]
            if need:
                cache.update(stransform(scaled, dt, cfg.cycle, ks=need, nfft=nfft, spectrum=X))
            for k in [k for k in cache if k < kc - nflen]:      # evict (grid is ascending)
                del cache[k]
            if not valid.any():
                raise RuntimeError("no valid frequency bin for the spectral average")
            S = np.stack([cache[int(k)] for k in ks[valid]], axis=-1)
            denom = float(valid.sum())
        else:
            S = SG[:, :, jf * nflen2:(jf + 1) * nflen2]
            if cfg.ave:                                         # Fortran checks validity only here
                S = S[:, :, valid]
                denom = float(valid.sum())
            else:
                denom = float(nflen2)

        wl = int(wlens[jf])
        one = dop_one_frequency(S, denom, wl, cfg, angles)
        res["dop"][:, jf], res["lin"][:, jf], res["lin_s"][:, jf] = one["dop"], one["lin"], one["lin_s"]
        if keep_vectors:
            res["a"][:, jf], res["b"][:, jf], res["p"][:, jf] = one["a"], one["b"], one["p"]
        res["n_bad"] += one["n_bad"]

    if res["n_bad"] and verbose:
        print(f"[WARN] {res['n_bad']} (time,freq) points had an invalid state vector -> DOP=0")
    return grid, res, cfg
