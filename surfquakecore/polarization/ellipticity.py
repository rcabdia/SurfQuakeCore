#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ellipticity.py — Rayleigh-wave ellipticity (H/V) with DOP-E
===========================================================

Python port of DOP-E v1.2 (Fortran, M. Schimmel, 2019) on top of the SurfQuake
DOP core (polarization/dop.py) and S-transform (data_processing/wavelet.py).

    Please cite : Berbellini, Schimmel, Ferreira & Morelli (GJI, 2018)
                  Schimmel & Gallart (BSSA, 2004)
                  Schimmel et al. (G-cubed, 2011)

H/V = |b_H| * (|b|/|a|) / |a_Z|    if |a_Z| > 1/sqrt(2)
      |a_H| * (|a|/|b|) / |b_Z|    otherwise            (x BB, the vertical scale factor)

Use from Python:   res = dop_e(z, n, e, dt, f1=0.02, f2=0.2)
From the CLI:      surfquake ellipticity -p project.pkl -c ellip_config.ini -o ./out
Plot a result:     surfquake ellipplot -f ./out/IU.ANMO.00.BH.ellip
                   EllipticityResult.from_pickle("IU.ANMO.00.BH.ellip").plot()

Components: Z/N/E (Z/1/2, Z/Y/X renamed, or oriented with the inventory), or already rotated
Z/R/T and L/Q/T. The H/V does not depend on the horizontal rotation. The azimuth of the plane
of motion is geographic when the record is Z/N/E or when the back-azimuth is in the header
of a rotated record; otherwise it is measured from the radial direction (frame 'ZRT').
"""
from __future__ import annotations

import gzip
import os
import pickle
import warnings
from dataclasses import asdict, dataclass, field
from typing import Optional, Union

import numpy as np
from obspy import Stream, UTCDateTime, read

from surfquakecore.polarization.dop import (DopSettings, WLEN_AUTO, analysis_frame, dop_scan,
                                            parse_wlen, three_component_groups)
from surfquakecore.polarization.ellipticity_parse import load_ellipticity_configuration
from surfquakecore.polarization.structures import EllipticityConfig


# =============================================================================
# 1.  RESULT CONTAINER + OUTPUT
# =============================================================================
@dataclass
class DopResult:
    time: np.ndarray                 # (nsamp,)  beg + i*dt
    freq: np.ndarray                 # (nfreq,)  centre frequencies [Hz]
    degpol: np.ndarray               # (nsamp,nfreq) elliptical DOP
    linearity: np.ndarray            # (nsamp,nfreq) 1-|b|/|a|
    lin_smooth: np.ndarray           # (nsamp,nfreq) moving mean/median of linearity
    azimuth: np.ndarray              # (nsamp,nfreq) deg, retrograde motion assumed
    a: np.ndarray                    # (nsamp,nfreq,3) semi-major unit vector (Z,N,E)
    b: np.ndarray                    # (nsamp,nfreq,3) semi-minor unit vector
    p: np.ndarray                    # (nsamp,nfreq,3) planarity vector
    hv: np.ndarray                   # (nsamp,nfreq)   H/V (BB already undone)
    rba: np.ndarray                  # (nsamp,nfreq)   |b|/|a| or |a|/|b|
    zdeg_meas: np.ndarray            # (nsamp,nfreq)   |asin(p_Z)| [deg]
    wdeg_meas: np.ndarray            # (nsamp,nfreq)   |asin(a_Z)| [deg]
    params: dict = field(default_factory=dict)
    n_bad_state: int = 0
    reftime: Optional[object] = None

    def mask(self, dopm=None):
        return self.degpol > (self.params.get("dopm", 0.7) if dopm is None else dopm)

    def table(self, dopm=None):
        """Dict of 1-D arrays for all points with DOP > dopm."""
        m = self.mask(dopm)
        it, jf = np.nonzero(m)
        return dict(time=self.time[it], freq=self.freq[jf], dop=self.degpol[m],
                    linearity=self.linearity[m], azimuth=self.azimuth[m],
                    hv=self.hv[m], rba=self.rba[m],
                    a=self.a[m], b=self.b[m], zdeg=self.zdeg_meas[m], wdeg=self.wdeg_meas[m])

    def degpol_at(self, freq):
        """(time, DOP) at the centre frequency closest to `freq` (Fortran: fre=)."""
        j = int(np.argmin(np.abs(self.freq - freq)))
        return self.time, self.degpol[:, j], self.freq[j]

    def hv_curve(self, dopm=None):
        """
        H/V statistics per centre frequency over the points with DOP > dopm.
        returns dict(freq, n, median, p16, p84)   (NaN where no point survives)
        """
        m = self.mask(dopm)
        return hv_statistics(self.freq, [self.hv[m[:, j], j] for j in range(len(self.freq))])

    def write_azi_dopm(self, path="azi_dopm.asc", *, dopm=None, hv=False, semi=False,
                       zwout=False, BB=None):
        """Write the same ASCII file as the Fortran (azi_dopm.asc), incl. its column layouts."""
        BB = self.params.get("BB", 10.0) if BB is None else BB
        rt = self.reftime
        with open(path, "w") as f:
            if rt is not None:
                f.write(f"{rt.year:4d} {rt.julday:3d} {rt.hour:2d} {rt.minute:2d} "
                        f"{rt.second:2d} {int(rt.microsecond / 1000):3d}\n")
            else:
                f.write("   0   0  0  0  0   0\n")
            m = self.mask(dopm)
            for jf, fff in enumerate(self.freq):
                for ns in np.nonzero(m[:, jf])[0]:
                    s = (f"{self.azimuth[ns, jf]:8.3f} {fff:14.10f} {self.degpol[ns, jf]:8.5f} "
                         f"{self.time[ns]:14.5f} {self.linearity[ns, jf]:6.4f}")
                    ab = self.a[ns, jf].tolist() + self.b[ns, jf].tolist()
                    hvv, rba = self.hv[ns, jf], self.rba[ns, jf]
                    if semi and not zwout:
                        s += "".join(f" {v:12.7f}" for v in ab)
                        if hv:
                            s += f" {hvv:14.6f} {rba:14.6f}"
                    elif hv and not zwout:
                        s += f" {hvv:14.6f} {rba:14.6f}"
                    elif zwout:
                        if hv:      # Fortran format 82 writes rhv *without* BB (kept as is)
                            s += f" {hvv / BB:14.6f} {rba:14.6f}"
                        s += f" {self.zdeg_meas[ns, jf]:9.4f} {self.wdeg_meas[ns, jf]:9.4f}"
                    f.write(s + "\n")
        return path


def hv_statistics(freq, values_per_freq):
    """Median and 16/84 percentiles of H/V per frequency (finite, positive values only)."""
    nf = len(freq)
    out = dict(freq=np.asarray(freq, float), n=np.zeros(nf, int),
               median=np.full(nf, np.nan), p16=np.full(nf, np.nan), p84=np.full(nf, np.nan))
    for j, v in enumerate(values_per_freq):
        v = np.asarray(v, float)
        v = v[np.isfinite(v) & (v > 0)]
        out["n"][j] = v.size
        if v.size:
            out["p16"][j], out["median"][j], out["p84"][j] = np.percentile(v, [16, 50, 84])
    return out


# =============================================================================
# 2.  DRIVER  (one station, arrays)
# =============================================================================
def dop_e(z, n, e, dt, *, beg=0.0, reftime=None,
          f1=0.0, f2=0.0, nfreq=50, flog=False,
          cycle=3.0, nocyc=0.0, mocyc=0.0,
          wlen=WLEN_AUTO, wfac=0.5, wlenf=0, pw=4.0, nflen=2,
          ave=False, med=False,
          dopm=0.7, ell=1.0, zdeg=15.0, wdeg=15.0,
          BB=10.0, nsamp=0, strict=False, frame="ZNE", verbose=True) -> DopResult:
    """
    DOP-E for one station (names follow the Fortran command line).

    z, n, e : 1-D arrays (vertical, north, east), or (vertical, radial, transverse) with
              frame='ZRT' (the azimuth is then measured from the radial direction).
    dt      : sample interval [s]
    f1, f2  : band [Hz];  nfreq: number of centre frequencies (may change); flog: log10 grid
    cycle   : periods in the 2-sigma Gaussian width (S-transform). nocyc/mocyc: fixed Gaussian
    wlen    : DOP window. 'auto' (default) = wfac x the S-transform window at every frequency,
              or a number of samples (legacy). wlenf > 0: legacy wlen = nint(wlenf*f2/f)
    pw      : power of the projection;  nflen: 2*nflen+1 bins averaged;  ave, med: see DopSettings
    dopm    : output threshold;  ell: linearity < ell;  zdeg, wdeg: angular filters [deg]
    BB      : vertical scale factor;  nsamp: use only the first nsamp samples
    """
    sigs = np.vstack([np.asarray(z, float), np.asarray(n, float), np.asarray(e, float)])
    cfg = DopSettings(cycle=cycle, nocyc=nocyc, mocyc=mocyc, wlen=wlen, wfac=wfac, wlenf=wlenf,
                      pw=pw, nflen=nflen, ave=ave, med=med, mode="rayleigh", ell=ell, zdeg=zdeg,
                      wdeg=wdeg, BB=BB, strict=strict)
    grid, r, cfg = dop_scan(sigs, dt, f1, f2, nfreq, flog, cfg, nsamp=nsamp,
                            keep_vectors=True, verbose=verbose)
    A, Bv, P, linear = r["a"], r["b"], r["p"], r["lin"]
    nsamp = linear.shape[0]

    azi = np.degrees(np.arctan2(P[..., 2], P[..., 1])) - 90.0
    azi = np.where(azi > 180.0, azi - 360.0, azi)
    azi = np.where(azi < -180.0, azi + 360.0, azi)

    ra1, rb1 = A[..., 0], Bv[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        use_b = np.abs(ra1) > 0.70710678
        rbh = np.hypot(Bv[..., 1], Bv[..., 2])
        rah = np.hypot(A[..., 1], A[..., 2])
        rba = np.where(use_b, 1.0 - linear, 1.0 / (1.0 - linear))
        rhv = np.where(use_b, rbh * rba / np.abs(ra1), rah * rba / np.abs(rb1))
    time = beg + np.arange(nsamp) * dt

    params = dict(dt=dt, f1=grid["f1"], f2=grid["f2"], nfreq=grid["nfreq"], dfstep=grid["dfstep"],
                  df=grid["df"], cycle=cfg.cycle, nocyc=cfg.nocyc, wlen=cfg.wlen, wfac=wfac,
                  wlenf=wlenf, wlen_samples=r["wlen"], pow=pw, nflen=nflen, ave=ave, med=med,
                  dopm=dopm, ell=ell, zdeg=zdeg, wdeg=wdeg, BB=BB, flog=flog, frame=frame)
    return DopResult(time, grid["fcents"], r["dop"], linear, r["lin_s"], azi, A, Bv, P,
                     BB * rhv, rba,
                     np.degrees(np.abs(np.arcsin(np.clip(P[..., 0], -1, 1)))),
                     np.degrees(np.abs(np.arcsin(np.clip(ra1, -1, 1)))),
                     params, r["n_bad"], reftime)


# =============================================================================
# 3.  POOLED RESULT OF ONE STATION  (pickle, re-plot, re-filter later)
# =============================================================================
def _to_timestamp(t):
    if t is None:
        return None
    if isinstance(t, (int, float, np.floating, np.integer)):
        return float(t)
    return UTCDateTime(t).timestamp


class EllipticityResult:
    """
    H/V (Rayleigh-wave ellipticity) of one station, pooled over all its segments.

    Every (time, frequency) point with DOP > dopm is stored (the DOP-E output after the
    zdeg/wdeg/ell filters), so the curve can be recomputed later with a stricter DOP
    threshold, for a time window or a band, plotted, merged with other runs or exported.

        res = EllipticityResult.from_pickle("./ellip_out/IU.ANMO.00.BH.ellip")
        res.plot()                                  # interactive
        res.plot(save_path="./figs", dopm=0.85)     # stricter threshold -> png
        c = res.curve(tmin="2011-03-11T06:20", tmax="2011-03-11T07:00")
        t = res.table()                             # dict of 1-D arrays (one per point)

    Points (res.points, dict of 1-D arrays):
        time       POSIX timestamp [s] (UTCDateTime(t) gives the date)
        fidx       index in res.ref_freq (the reference frequency grid of the run)
        dop        DOP-E degree of polarization
        hv         H/V
      detail = 'all' also stores:
        rba        |b|/|a| (or |a|/|b|)
        azimuth    azimuth of the plane of motion [deg] (see res.frame)
        linearity  1 - |b|/|a|
        zdeg, wdeg measured angles [deg] (plane vs vertical, semi-major vs H/V)

    frame : 'ZNE' -> geographic azimuth; 'ZRT' -> azimuth from the radial direction;
            'mixed' -> segments with both (use the azimuth with care).
    """

    EXT = ".ellip"
    FIELDS_HV = ("time", "fidx", "dop", "hv")
    FIELDS_ALL = FIELDS_HV + ("rba", "azimuth", "linearity", "zdeg", "wdeg")
    _DTYPES = dict(time=np.float64, fidx=np.int32)              # the rest float32

    def __init__(self, sid: str, ref_freq, dopm: float, *, flog: bool = True,
                 detail: str = "all", band=None, config: Optional[dict] = None):
        if detail not in ("all", "hv"):
            raise ValueError("detail must be 'all' or 'hv'")
        self.sid = sid
        self.ref_freq = np.asarray(ref_freq, float)
        self.flog = bool(flog)
        self.dopm = float(dopm)
        self.detail = detail
        self.band = None if band is None else tuple(float(b) for b in band)
        self.config = config                    # configuration of the run (dict)
        self.params = {}                        # DOP-E parameters of the first segment
        self.segments = []                      # one dict per analysed segment
        self.components = None                  # 'ZNE', 'ZRT', 'LQT' or 'mixed'
        self.frame = None                       # 'ZNE', 'ZRT' or 'mixed'
        self.created = UTCDateTime().isoformat()
        self._chunks = {k: [] for k in self.fields}
        self._points = None

    # ------------------------------------------------------------------ storage
    @property
    def fields(self):
        return self.FIELDS_ALL if self.detail == "all" else self.FIELDS_HV

    @property
    def points(self) -> dict:
        if self._chunks is None:
            return self._points
        if self._points is None:
            self._points = {k: (np.concatenate(v).astype(self._DTYPES.get(k, np.float32))
                                if v else np.empty(0, self._DTYPES.get(k, np.float32)))
                            for k, v in self._chunks.items()}
        return self._points

    @property
    def n_points(self) -> int:
        return int(self.points["hv"].size)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_points"] = self.points
        state["_chunks"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def _ref_index(self, freq):
        freq = np.asarray(freq, float)
        if self.flog:
            return np.abs(np.log(freq[:, None].clip(1e-12)) -
                          np.log(self.ref_freq[None, :].clip(1e-12))).argmin(1)
        return np.abs(freq[:, None] - self.ref_freq[None, :]).argmin(1)

    @staticmethod
    def _merge_label(old, new):
        return new if old in (None, new) else "mixed"

    def add_segment(self, res: DopResult, *, components: str = "ZNE", start=None, end=None):
        """Add the points with DOP > self.dopm of one DOP-E result (one segment)."""
        if self._chunks is None:                                # loaded from a pickle
            self._chunks = {k: [v] for k, v in self._points.items()}
        m = res.mask(self.dopm)
        it, jf = np.nonzero(m)
        t0 = res.reftime.timestamp if res.reftime is not None else 0.0
        vals = dict(time=t0 + res.time[it], fidx=self._ref_index(res.freq)[jf],
                    dop=res.degpol[m], hv=res.hv[m], rba=res.rba[m], azimuth=res.azimuth[m],
                    linearity=res.linearity[m], zdeg=res.zdeg_meas[m], wdeg=res.wdeg_meas[m])
        for k in self.fields:
            self._chunks[k].append(np.asarray(vals[k]).astype(self._DTYPES.get(k, np.float32)))
        self._points = None
        frame = res.params.get("frame", "ZNE")
        if not self.params:
            self.params = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in res.params.items()}
        self.components = self._merge_label(self.components, components)
        self.frame = self._merge_label(self.frame, frame)
        self.segments.append(dict(start=None if start is None else str(start),
                                  end=None if end is None else str(end),
                                  npts=int(res.time.size), dt=float(res.params.get("dt", 0.0)),
                                  n_points=int(it.size), components=components, frame=frame,
                                  n_bad_state=int(res.n_bad_state)))
        return int(it.size)

    # ---------------------------------------------------------------- selection
    def select(self, dopm=None, tmin=None, tmax=None, fmin=None, fmax=None) -> np.ndarray:
        """
        Boolean mask over the points. dopm can only be stricter than the one of the run
        (weaker points were not stored); tmin/tmax: UTCDateTime, ISO string or timestamp.
        """
        p = self.points
        m = np.ones(p["hv"].size, bool)
        if dopm is not None:
            if dopm < self.dopm:
                warnings.warn(f"{self.sid}: points with DOP <= {self.dopm:g} were not stored; "
                              f"dopm={dopm:g} acts as {self.dopm:g}")
            m &= p["dop"] > dopm
        t0, t1 = _to_timestamp(tmin), _to_timestamp(tmax)
        if t0 is not None:
            m &= p["time"] >= t0
        if t1 is not None:
            m &= p["time"] <= t1
        f = self.ref_freq[p["fidx"]]
        if fmin is not None:
            m &= f >= fmin
        if fmax is not None:
            m &= f <= fmax
        return m

    def values_per_freq(self, **sel) -> list:
        """List (one array per reference frequency) of the H/V values of the selection."""
        m = self.select(**sel)
        hv, fidx = self.points["hv"][m].astype(float), self.points["fidx"][m]
        order = np.argsort(fidx, kind="stable")
        bounds = np.searchsorted(fidx[order], np.arange(len(self.ref_freq) + 1))
        return [hv[order[bounds[j]:bounds[j + 1]]] for j in range(len(self.ref_freq))]

    def curve(self, **sel) -> dict:
        """H/V statistics per reference frequency: dict(freq, n, median, p16, p84)."""
        return hv_statistics(self.ref_freq, self.values_per_freq(**sel))

    def table(self, **sel) -> dict:
        """Dict of 1-D arrays with the selected points (+ 'freq' [Hz])."""
        m = self.select(**sel)
        out = {k: v[m] for k, v in self.points.items()}
        out["freq"] = self.ref_freq[out["fidx"]]
        return out

    def time_span(self):
        t = self.points["time"]
        return (UTCDateTime(float(t.min())), UTCDateTime(float(t.max()))) if t.size else (None, None)

    # ------------------------------------------------------------------- output
    def write_txt(self, path: str, **sel) -> str:
        """H/V curve as text: freq n median p16 p84."""
        c = self.curve(**sel)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savetxt(path, np.c_[c["freq"], c["n"], c["median"], c["p16"], c["p84"]],
                   fmt="%14.8f %8d %12.6f %12.6f %12.6f",
                   header="freq[Hz] n median_HV p16_HV p84_HV")
        return path

    def plot(self, save_path: Optional[str] = None, *, dopm=None, tmin=None, tmax=None,
             x_axis="frequency", xscale="log", yscale="log", log_hv=False, cloud=True,
             extension="png", show: Optional[bool] = None):
        """
        Plot the H/V curve (median + 16-84 % bars, every H/V value as a grey cloud).

        save_path : folder (-> <sid>.hv.<extension>) or file name; None -> interactive window
        dopm, tmin, tmax : selection (see select)
        returns the file path (or None when shown)
        """
        sel = dict(dopm=dopm, tmin=tmin, tmax=tmax)
        c = self.curve(**sel)
        values = self.values_per_freq(**sel) if cloud else None
        path = None
        if save_path:
            path = (save_path if os.path.splitext(save_path)[1] and not os.path.isdir(save_path)
                    else os.path.join(save_path, f"{self.sid}.hv.{extension}"))
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        title = self.sid
        if tmin is not None or tmax is not None:
            t0, t1 = self.time_span()
            t0 = UTCDateTime(_to_timestamp(tmin)) if tmin is not None else t0
            t1 = UTCDateTime(_to_timestamp(tmax)) if tmax is not None else t1
            title += f"  {t0.strftime('%Y-%m-%d %H:%M')} - {t1.strftime('%Y-%m-%d %H:%M')}"
        return plot_hv_curve(title, c, path, values=values, x_axis=x_axis, xscale=xscale,
                             yscale=yscale, dopm=self.dopm if dopm is None else max(dopm, self.dopm),
                             log_hv=log_hv, band=self.band,
                             show=(path is None) if show is None else show)

    def to_pickle(self, folder_path: str, compress: bool = True, overwrite: bool = True) -> str:
        """Write <folder>/<sid>.ellip (gzip pickle). overwrite=False adds _1, _2 ..."""
        os.makedirs(folder_path, exist_ok=True)
        base = os.path.join(folder_path, self.sid)
        path, counter = base + self.EXT, 1
        while not overwrite and os.path.exists(path):
            path, counter = f"{base}_{counter}{self.EXT}", counter + 1
        with (gzip.open if compress else open)(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @staticmethod
    def from_pickle(filepath: str) -> "EllipticityResult":
        """Load a .ellip file (gzip-compressed or not)."""
        with open(filepath, "rb") as f:
            gz = f.read(2) == b"\x1f\x8b"
        with (gzip.open if gz else open)(filepath, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, EllipticityResult):
            raise TypeError(f"{filepath} does not contain an EllipticityResult")
        return obj

    @classmethod
    def merge(cls, results, sid: Optional[str] = None) -> "EllipticityResult":
        """
        Pool several results (e.g. runs over different months) on the same reference grid.
        The merged dopm is the strictest of the inputs; weaker points are dropped.
        """
        results = list(results)
        if not results:
            raise ValueError("nothing to merge")
        first = results[0]
        for r in results[1:]:
            if r.ref_freq.shape != first.ref_freq.shape or \
                    not np.allclose(r.ref_freq, first.ref_freq, rtol=1e-6):
                raise ValueError(f"{r.sid}: different reference frequency grid, cannot merge")
        sids = {r.sid for r in results}
        detail = "all" if all(r.detail == "all" for r in results) else "hv"
        out = cls(sid or (first.sid if len(sids) == 1 else "merged"), first.ref_freq,
                  max(r.dopm for r in results), flog=first.flog, detail=detail,
                  band=first.band, config=first.config)
        out.params = dict(first.params)
        for r in results:
            m = r.points["dop"] > out.dopm
            for k in out.fields:
                out._chunks[k].append(r.points[k][m])
            out.segments += r.segments
            out.components = cls._merge_label(out.components, r.components)
            out.frame = cls._merge_label(out.frame, r.frame)
        return out

    def __repr__(self):
        t0, t1 = self.time_span()
        span = f"{t0} - {t1}" if t0 is not None else "no points"
        return (f"EllipticityResult({self.sid}: {self.n_points} points with DOP > {self.dopm:g}, "
                f"{len(self.segments)} segments, {len(self.ref_freq)} frequencies "
                f"{self.ref_freq.min():g}-{self.ref_freq.max():g} Hz, components "
                f"{self.components}, frame {self.frame}, {span})")


# =============================================================================
# 4.  PLOT OF AN H/V CURVE
# =============================================================================
# frequencies with fewer H/V values are not plotted (their median is not meaningful)
PLOT_MIN_POINTS = 5
# grey cloud: at most this many H/V values per frequency (random, reproducible subset)
PLOT_MAX_CLOUD = 400


def _plain_log_ticks(axes):
    """Log axes labelled 0.02, 0.05, 0.1, 0.2 ... instead of only the powers of ten."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    for axis in axes:
        axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())


def _draw_hv_curve(ax, c, values=None, x_axis="frequency", xscale="log", yscale="log",
                   dopm=None, log_hv=False, band=None):
    period = x_axis == "period"
    ylog_axis = yscale == "log" and not log_hv
    tr = np.log10 if log_hv else np.asarray
    ok = c["n"] >= PLOT_MIN_POINTS
    if period:
        ok &= c["freq"] > 0
    ax.set_xscale(xscale)
    ax.set_yscale("log" if ylog_axis else "linear")

    if not ok.any():
        ax.text(0.5, 0.5, f"no frequency with >= {PLOT_MIN_POINTS} H/V values",
                ha="center", va="center", transform=ax.transAxes)
    else:
        f = c["freq"][ok]
        x = 1.0 / f if period else f
        med, lo, hi = tr(c["median"][ok]), tr(c["p16"][ok]), tr(c["p84"][ok])

        # every measured H/V (subsampled), behind the statistics
        if values is not None:
            rng = np.random.default_rng(0)
            for xj, v in zip(x, [values[j] for j in np.nonzero(ok)[0]]):
                v = np.asarray(v, float)
                v = v[np.isfinite(v) & (v > 0)]
                if v.size > PLOT_MAX_CLOUD:
                    v = rng.choice(v, PLOT_MAX_CLOUD, replace=False)
                ax.plot(np.full(v.size, xj), tr(v), ".", color="0.6", ms=2, alpha=0.35,
                        zorder=1, rasterized=True)

        order = np.argsort(x)
        x, f, med, lo, hi = x[order], f[order], med[order], lo[order], hi[order]
        ax.errorbar(x, med, yerr=[med - lo, hi - med], fmt="o-", color="C0", ms=4,
                    lw=1.5, elinewidth=1, capsize=3, zorder=3, label="median (16-84 %)")

        # the outliers of the grey cloud must not squash the curve: fit the axis to the
        # bars, and only to those inside the band-pass (outside it the H/V is not reliable)
        inside = np.ones(f.size, bool) if band is None else (f >= band[0]) & (f <= band[1])
        if not inside.any():
            inside[:] = True
        ymin, ymax = np.nanmin(lo[inside]), np.nanmax(hi[inside])
        if log_hv:
            pad = 0.15 * (ymax - ymin) if ymax > ymin else 0.1
            ax.set_ylim(ymin - pad, ymax + pad)
        elif ylog_axis:
            ax.set_ylim(ymin / 2.0, ymax * 2.0)
        else:
            ax.set_ylim(0.0, ymax * 1.4)

        # shade the frequencies removed by the band-pass
        if band is not None:
            xl, xr = ax.get_xlim()
            edges = sorted(1.0 / b if period else b for b in band)
            shade = dict(color="0.85", alpha=0.6, lw=0, zorder=0)
            if xl < edges[0]:
                ax.axvspan(xl, edges[0], label="outside band-pass", **shade)
            if edges[1] < xr:
                ax.axvspan(edges[1], xr, label=None if xl < edges[0] else "outside band-pass",
                           **shade)
            ax.set_xlim(xl, xr)

        n_total = int(np.sum(c["n"]))
        title = f"{n_total} H/V values" + (f", DOP > {dopm:g}" if dopm is not None else "")
        ax.legend(loc="best", frameon=False, title=title, title_fontsize=8, fontsize=9)

    ax.set_xlabel("Period [s]" if period else "Frequency [Hz]")
    ax.set_ylabel(r"$\log_{10}$(H/V)" if log_hv else "H/V (Rayleigh ellipticity)")
    if log_hv:
        ax.axhline(0.0, color="0.3", lw=0.8, ls="--", zorder=2)      # H/V = 1
    elif not ylog_axis:
        ax.axhline(1.0, color="0.3", lw=0.8, ls="--", zorder=2)
    axes = []           # log axes that get plain-number tick labels
    if xscale == "log":
        axes.append(ax.xaxis)
    if ylog_axis:
        axes.append(ax.yaxis)
    # the other quantity on the top axis (log only: 1/x is not readable on a linear axis)
    if xscale == "log" and ok.any():
        top = ax.secondary_xaxis("top", functions=(lambda v: 1.0 / np.maximum(v, 1e-12),
                                                   lambda v: 1.0 / np.maximum(v, 1e-12)))
        top.set_xlabel("Frequency [Hz]" if period else "Period [s]")
        axes.append(top.xaxis)
    _plain_log_ticks(axes)
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", alpha=0.12)


def plot_hv_curve(sid, c, path=None, values=None, x_axis="frequency", xscale="log", yscale="log",
                  dopm=None, log_hv=False, band=None, show=False):
    """
    H/V curve of one station.

    c       : dict(freq, n, median, p16, p84) from hv_statistics
    path    : file to save (any matplotlib format); None and show=True -> interactive window
    values  : optional list (one array per frequency) of every measured H/V -> grey cloud
    x_axis  : "frequency" [Hz] or "period" [s];  xscale / yscale : "log" or "linear"
    log_hv  : plot log10(H/V) (0 = H/V of 1). The y axis is then linear whatever yscale is
              (the log is already in the values).
    band    : (fmin, fmax) [Hz] of the band-pass applied before DOP-E, or None. Outside it
              the plot is shaded, and the y limits are fitted to the frequencies inside it.
    """
    opts = dict(values=values, x_axis=x_axis, xscale=xscale, yscale=yscale, dopm=dopm,
                log_hv=log_hv, band=band)
    if path is not None and not show:
        # no pyplot: works in batch / headless runs whatever the interactive backend is
        from matplotlib.figure import Figure
        fig = Figure(figsize=(7.5, 4.6))
        ax = fig.subplots()
        _draw_hv_curve(ax, c, **opts)
        fig.suptitle(sid, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        return path

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    _draw_hv_curve(ax, c, **opts)
    fig.suptitle(sid, fontsize=11)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return path


# =============================================================================
# 5.  PROJECT PROCESSING  (style of CoincidenceTrigger)
# =============================================================================
RESPONSE_UNITS = ("DISP", "VEL", "ACC", "DEF")


def parse_pre_filt(value):
    """'auto' | 'none' | 'f1,f2,f3,f4' (Hz, increasing) -> 'auto', None or a 4-tuple."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        vals = [float(v) for v in value]
    else:
        s = str(value).strip().lower()
        if s == "auto":
            return "auto"
        if s in ("", "none", "off", "false"):
            return None
        try:
            vals = [float(v) for v in s.replace(",", " ").replace(";", " ").split()]
        except ValueError:
            raise ValueError(f"[Preprocess] pre_filt must be auto, none or 4 frequencies, "
                             f"got {value!r}")
    if len(vals) != 4 or not all(0 <= a < b for a, b in zip(vals, vals[1:])):
        raise ValueError(f"[Preprocess] pre_filt needs 4 increasing frequencies [Hz], got {value!r}")
    return tuple(vals)


class Ellipticity:
    """
    Rayleigh-wave ellipticity (H/V) for every 3-component station of a SurfProject.

    projects        : list of SurfProject (e.g. from split_by_time_spans), one per segment
    config          : path to ellip_config.ini or an EllipticityConfig
    output_folder   : results
    inventory       : obspy Inventory to orient Z/1/2 sensors and/or to remove the instrument
                      response ([Preprocess] remove_response)

    Components: Z/N/E (Z/1/2, Z/Y/X renamed or oriented), Z/R/T or L/Q/T (see the module doc).

    Output (per station NET.STA.LOC.BAND):
        <id>_<YYYYMMDDTHHMMSS>.azi_dopm.asc   DOP-E file of each segment ([Output] write_azi_dopm)
        <id>.hv.txt                           H/V curve over all segments: freq n median p16 p84
        <id>.hv.png                           plot of the curve ([Output] plot)
        <id>.ellip                            EllipticityResult (pickle) to re-plot / re-filter
                                              later ([Output] pickle; surfquake ellipplot)
    After run(), self.results holds the EllipticityResult of every station.
    """

    # kept here for backward compatibility
    PLOT_MIN_POINTS = PLOT_MIN_POINTS
    PLOT_MAX_CLOUD = PLOT_MAX_CLOUD
    _plain_log_ticks = staticmethod(_plain_log_ticks)

    def __init__(self, projects: list, config: Union[str, EllipticityConfig], output_folder: str,
                 inventory=None, verbose: bool = True):
        self.projects = projects
        self.output_folder = output_folder
        self.inventory = inventory
        self.verbose = verbose
        if isinstance(config, str) and os.path.isfile(config):
            self.config = load_ellipticity_configuration(config)
        elif isinstance(config, EllipticityConfig):
            self.config = config
        else:
            raise ValueError(f"config {config} is not valid. It must be either a valid "
                             f"ellip_config.ini file or an EllipticityConfig instance.")
        self._check_config()
        b = self.config.band
        # reference grid to pool the H/V of all segments (segment grids may differ slightly)
        self.ref_freq = (np.geomspace(b.f1, b.f2, b.nfreq) if b.flog
                         else np.linspace(b.f1, b.f2, b.nfreq))
        self.results = {}
        os.makedirs(self.output_folder, exist_ok=True)

    def _check_config(self):
        b, d = self.config.band, self.config.dop
        if not 0.0 <= b.f1 < b.f2:
            raise ValueError("[Band] needs 0 <= f1 < f2")
        if b.flog and b.f1 <= 0:
            raise ValueError("[Band] flog = True needs f1 > 0")
        if b.nfreq < 2:
            raise ValueError("[Band] nfreq must be >= 2")
        if not 0.0 <= b.dopm < 1.0:
            raise ValueError("[Band] dopm must be in [0, 1)")
        try:
            d.wlen = parse_wlen(d.wlen)
        except ValueError as err:
            raise ValueError(f"[DOP] {err}")
        if d.wlen == WLEN_AUTO and not d.wlenf > 0 and not d.wfac > 0:
            raise ValueError("[DOP] wlen = auto needs wfac > 0")
        if d.wlenf < 0 or d.nflen < 0:
            raise ValueError("[DOP] wlenf and nflen must be >= 0")
        if d.cycle <= 0.01 and d.nocyc <= 0 and d.mocyc == 0:
            raise ValueError("[DOP] give cycle > 0, or nocyc / mocyc")

        pre = self.config.preprocess
        pre.units = str(pre.units).strip().upper()
        if pre.units not in RESPONSE_UNITS:
            raise ValueError(f"[Preprocess] units must be one of {', '.join(RESPONSE_UNITS)}")
        self._pre_filt = parse_pre_filt(pre.pre_filt)
        if pre.remove_response and self.inventory is None:
            raise ValueError("[Preprocess] remove_response = True needs the inventory (-i)")

        o = self.config.output
        o.plot_x, o.plot_xscale, o.plot_yscale = (str(v).strip().lower() for v in
                                                  (o.plot_x, o.plot_xscale, o.plot_yscale))
        o.pickle_detail = str(o.pickle_detail).strip().lower()
        if o.plot_x not in ("frequency", "period"):
            raise ValueError("[Output] plot_x must be frequency or period")
        if o.plot_xscale not in ("log", "linear") or o.plot_yscale not in ("log", "linear"):
            raise ValueError("[Output] plot_xscale and plot_yscale must be log or linear")
        if o.pickle_detail not in ("all", "hv"):
            raise ValueError("[Output] pickle_detail must be all or hv")

    # ----------------------------------------------------------------------------
    def _pre_filt_for(self, tr):
        """pre_filt of remove_response for one trace ('auto': around [Band] f1-f2)."""
        if self._pre_filt != "auto":
            return self._pre_filt
        b = self.config.band
        fny = 0.5 * tr.stats.sampling_rate
        if b.f1 > 0:
            lo = (0.5 * b.f1, 0.75 * b.f1)
        else:
            flo = 2.0 / max(tr.stats.endtime - tr.stats.starttime, tr.stats.delta)
            lo = (0.5 * flo, flo)
        hi = (min(1.5 * b.f2, 0.8 * fny), min(2.0 * b.f2, 0.95 * fny))
        return lo + hi if lo[1] < hi[0] < hi[1] else None

    def _remove_response(self, st):
        pre = self.config.preprocess
        wl = pre.water_level if pre.water_level > 0 else None
        out = Stream()
        st.detrend("linear")
        for tr in st:
            try:
                tr.remove_response(inventory=self.inventory, output=pre.units,
                                   pre_filt=self._pre_filt_for(tr), water_level=wl, taper=True)
                out.append(tr)
            except Exception as err:
                rotated = tr.stats.channel[-1:].upper() in "RTLQ"
                print(f"[WARN] {tr.id}: cannot remove the instrument response ({err})"
                      + ("; remove it before rotating to R/T or L/Q/T" if rotated else "")
                      + "; trace skipped")
        return out

    def _read(self, files):
        st = Stream()
        for f in files:
            try:
                st += read(f)
            except Exception as err:
                print(f"[WARN] cannot read {f}: {err}")
        if len(st) == 0:
            return st
        st.merge(method=1, fill_value="interpolate", interpolation_samples=-1)
        pre = self.config.preprocess
        st.detrend("demean")
        if pre.remove_response:
            st = self._remove_response(st)
        if pre.fmin > 0 and pre.fmax > pre.fmin:
            from surfquakecore.data_processing.processing_methods import filter_trace
            for tr in st:
                filter_trace(tr, "bandpass", pre.fmin, pre.fmax, corners=4, zerophase=True)
        if pre.sampling_rate > 0:
            from surfquakecore.data_processing.processing_methods import safe_downsample
            st = Stream([safe_downsample(tr, pre.sampling_rate)
                         if tr.stats.sampling_rate > pre.sampling_rate else tr for tr in st])
        return st

    def _run(self, sigs, tr0, frame) -> DopResult:
        b, d = self.config.band, self.config.dop
        beg = float(tr0.stats.sac.get("b", 0.0)) if hasattr(tr0.stats, "sac") else 0.0
        return dop_e(sigs[0], sigs[1], sigs[2], tr0.stats.delta, beg=beg,
                     reftime=tr0.stats.starttime - beg,
                     f1=b.f1, f2=b.f2, nfreq=b.nfreq, flog=b.flog,
                     cycle=d.cycle, nocyc=d.nocyc, mocyc=d.mocyc, wlen=d.wlen, wfac=d.wfac,
                     wlenf=d.wlenf, pw=d.pow, nflen=d.nflen, ave=d.ave, med=d.med,
                     dopm=b.dopm, ell=b.ell, zdeg=b.zdeg, wdeg=b.wdeg, BB=d.bb,
                     frame=frame, verbose=self.verbose)

    def run_station(self, z, n, e) -> DopResult:
        """DOP-E of one Z/N/E record (Traces)."""
        return self._run(np.vstack([z.data, n.data, e.data]), z, "ZNE")

    def run_group(self, group) -> DopResult:
        """DOP-E of one ComponentGroup (Z/N/E, Z/R/T or L/Q/T, see analysis_frame)."""
        baz, inc = group.header_angles()
        sigs, frame = analysis_frame(group.data(), group.system, baz=baz, inc=inc,
                                     need_vertical=True, geographic=True)
        return self._run(sigs, group[0], frame)

    def _result(self, sid) -> EllipticityResult:
        if sid not in self.results:
            pre, b = self.config.preprocess, self.config.band
            band = (pre.fmin, pre.fmax) if pre.fmin > 0 and pre.fmax > pre.fmin else None
            self.results[sid] = EllipticityResult(
                sid, self.ref_freq, b.dopm, flog=b.flog, detail=self.config.output.pickle_detail,
                band=band, config=asdict(self.config))
        return self.results[sid]

    def process_segment(self, files):
        from surfquakecore.polarization.dop import ComponentGroup
        st = self._read(files)
        if len(st) == 0:
            return
        groups, _ = three_component_groups(st, inventory=self.inventory, verbose=self.verbose)
        out = self.config.output
        seg = self.config.preprocess.segment_length
        for group in groups:
            sid = group.id
            tr0 = group[0]
            t0, t1 = tr0.stats.starttime, tr0.stats.endtime
            nwin = int((t1 - t0 + tr0.stats.delta) // seg) if seg > 0 else 0
            starts = [t0 + i * seg for i in range(nwin)] if nwin > 0 else [t0]
            for ts in starts:
                if seg > 0:
                    part = ComponentGroup([tr.slice(ts, ts + seg - tr.stats.delta) for tr in group],
                                          group.system)
                else:
                    part = group
                try:
                    res = self.run_group(part)
                except Exception as err:
                    print(f"[WARN] {sid} {ts}: DOP-E failed: {err}")
                    continue
                n_pts = self._result(sid).add_segment(res, components=group.system,
                                                      start=part[0].stats.starttime,
                                                      end=part[0].stats.endtime)
                if self.verbose:
                    print(f"[INFO] {sid} {ts} ({'/'.join(group.system)}): {n_pts} points with "
                          f"DOP > {self.config.band.dopm}")
                if out.write_azi_dopm:
                    name = f"{sid}_{part[0].stats.starttime.strftime('%Y%m%dT%H%M%S')}.azi_dopm.asc"
                    res.write_azi_dopm(os.path.join(self.output_folder, name),
                                       hv=out.hv, semi=out.semi, zwout=out.zwout)

    def run(self):
        for i, project in enumerate(self.projects):
            print(f"[INFO] Ellipticity: segment {i + 1}/{len(self.projects)}")
            self.process_segment(project.data_files)
        return self.write_curves()

    def write_curves(self):
        curves = {}
        o = self.config.output
        for sid, res in self.results.items():
            c = res.curve()
            curves[sid] = c
            res.write_txt(os.path.join(self.output_folder, f"{sid}.hv.txt"))
            if o.plot:
                res.plot(os.path.join(self.output_folder, f"{sid}.hv.png"), x_axis=o.plot_x,
                         xscale=o.plot_xscale, yscale=o.plot_yscale, log_hv=o.log_hv, show=False)
            if o.pickle:
                path = res.to_pickle(self.output_folder)
                if self.verbose:
                    print(f"[INFO] {res}\n       -> {path}")
        print(f"[INFO] H/V curves written for {len(curves)} stations in {self.output_folder}")
        return curves

    @staticmethod
    def plot_curve(sid, c, path, values=None, x_axis="frequency", xscale="log", yscale="log",
                   dopm=None, log_hv=False, band=None):
        """Backward-compatible wrapper of plot_hv_curve (saves to `path`)."""
        return plot_hv_curve(sid, c, path, values=values, x_axis=x_axis, xscale=xscale,
                             yscale=yscale, dopm=dopm, log_hv=log_hv, band=band, show=False)
