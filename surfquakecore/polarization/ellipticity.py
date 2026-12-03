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
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
from obspy import Stream, read

from surfquakecore.polarization.dop import DopSettings, dop_scan, three_component_groups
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
          wlen=7, wlenf=0, pw=4.0, nflen=2,
          ave=False, med=False,
          dopm=0.7, ell=1.0, zdeg=15.0, wdeg=15.0,
          BB=10.0, nsamp=0, strict=False, verbose=True) -> DopResult:
    """
    DOP-E for one station (names follow the Fortran command line).

    z, n, e : 1-D arrays (vertical, north, east).   dt : sample interval [s]
    f1, f2  : band [Hz];  nfreq: number of centre frequencies (may change); flog: log10 grid
    cycle   : periods in the 2-sigma Gaussian width (S-transform). nocyc/mocyc: fixed Gaussian
    wlen    : DOP window [samples];  wlenf: frequency dependent window wlen = nint(wlenf*f2/f)
    pw      : power of the projection;  nflen: 2*nflen+1 bins averaged;  ave, med: see DopSettings
    dopm    : output threshold;  ell: linearity < ell;  zdeg, wdeg: angular filters [deg]
    BB      : vertical scale factor;  nsamp: use only the first nsamp samples
    """
    sigs = np.vstack([np.asarray(z, float), np.asarray(n, float), np.asarray(e, float)])
    cfg = DopSettings(cycle=cycle, nocyc=nocyc, mocyc=mocyc, wlen=wlen, wlenf=wlenf, pw=pw,
                      nflen=nflen, ave=ave, med=med, mode="rayleigh", ell=ell, zdeg=zdeg,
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
                  df=grid["df"], cycle=cfg.cycle, nocyc=cfg.nocyc, wlen=wlen, wlenf=wlenf, pow=pw,
                  nflen=nflen, ave=ave, med=med, dopm=dopm, ell=ell, zdeg=zdeg, wdeg=wdeg, BB=BB,
                  flog=flog)
    return DopResult(time, grid["fcents"], r["dop"], linear, r["lin_s"], azi, A, Bv, P,
                     BB * rhv, rba,
                     np.degrees(np.abs(np.arcsin(np.clip(P[..., 0], -1, 1)))),
                     np.degrees(np.abs(np.arcsin(np.clip(ra1, -1, 1)))),
                     params, r["n_bad"], reftime)


# =============================================================================
# 3.  PROJECT PROCESSING  (style of CoincidenceTrigger)
# =============================================================================
class Ellipticity:
    """
    Rayleigh-wave ellipticity (H/V) for every 3-component station of a SurfProject.

    projects        : list of SurfProject (e.g. from split_by_time_spans), one per segment
    config          : path to ellip_config.ini or an EllipticityConfig
    output_folder   : results
    inventory       : obspy Inventory to orient Z/1/2 sensors (optional)

    Output (per station NET.STA.LOC.BAND):
        <id>_<YYYYMMDDTHHMMSS>.azi_dopm.asc   DOP-E file of each segment ([Output] write_azi_dopm)
        <id>.hv.txt                           H/V curve over all segments: freq n median p16 p84
        <id>.hv.png                           plot of the curve ([Output] plot)
    """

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
        self._hv_pool = defaultdict(lambda: [[] for _ in range(len(self.ref_freq))])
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
        if d.wlen < 1 or d.nflen < 0:
            raise ValueError("[DOP] wlen must be >= 1 and nflen >= 0")
        if d.cycle <= 0.01 and d.nocyc <= 0 and d.mocyc == 0:
            raise ValueError("[DOP] give cycle > 0, or nocyc / mocyc")
        o = self.config.output
        o.plot_x, o.plot_xscale, o.plot_yscale = (str(v).strip().lower() for v in
                                                  (o.plot_x, o.plot_xscale, o.plot_yscale))
        if o.plot_x not in ("frequency", "period"):
            raise ValueError("[Output] plot_x must be frequency or period")
        if o.plot_xscale not in ("log", "linear") or o.plot_yscale not in ("log", "linear"):
            raise ValueError("[Output] plot_xscale and plot_yscale must be log or linear")

    # ----------------------------------------------------------------------------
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
        if pre.fmin > 0 and pre.fmax > pre.fmin:
            from surfquakecore.data_processing.processing_methods import filter_trace
            for tr in st:
                filter_trace(tr, "bandpass", pre.fmin, pre.fmax, corners=4, zerophase=True)
        if pre.sampling_rate > 0:
            from surfquakecore.data_processing.processing_methods import safe_downsample
            st = Stream([safe_downsample(tr, pre.sampling_rate)
                         if tr.stats.sampling_rate > pre.sampling_rate else tr for tr in st])
        return st

    def run_station(self, z, n, e) -> DopResult:
        b, d = self.config.band, self.config.dop
        beg = float(z.stats.sac.get("b", 0.0)) if hasattr(z.stats, "sac") else 0.0
        return dop_e(z.data, n.data, e.data, z.stats.delta, beg=beg,
                     reftime=z.stats.starttime - beg,
                     f1=b.f1, f2=b.f2, nfreq=b.nfreq, flog=b.flog,
                     cycle=d.cycle, nocyc=d.nocyc, mocyc=d.mocyc, wlen=d.wlen, wlenf=d.wlenf,
                     pw=d.pow, nflen=d.nflen, ave=d.ave, med=d.med,
                     dopm=b.dopm, ell=b.ell, zdeg=b.zdeg, wdeg=b.wdeg, BB=d.bb,
                     verbose=self.verbose)

    def _pool(self, sid, res: DopResult):
        m = res.mask(self.config.band.dopm)
        idx = np.abs(np.log(res.freq[:, None].clip(1e-12)) -
                     np.log(self.ref_freq[None, :])).argmin(1) if self.config.band.flog else \
            np.abs(res.freq[:, None] - self.ref_freq[None, :]).argmin(1)
        for j, jr in enumerate(idx):
            self._hv_pool[sid][jr].append(res.hv[m[:, j], j])

    def process_segment(self, files):
        st = self._read(files)
        if len(st) == 0:
            return
        groups, _ = three_component_groups(st, inventory=self.inventory, verbose=self.verbose)
        out = self.config.output
        seg = self.config.preprocess.segment_length
        for z0, n0, e0 in groups:
            sid = z0.id[:-1]
            t0, t1 = z0.stats.starttime, z0.stats.endtime
            nwin = int((t1 - t0 + z0.stats.delta) // seg) if seg > 0 else 0
            starts = [t0 + i * seg for i in range(nwin)] if nwin > 0 else [t0]
            for ts in starts:
                if seg > 0:
                    z, n, e = (tr.slice(ts, ts + seg - tr.stats.delta) for tr in (z0, n0, e0))
                else:
                    z, n, e = z0, n0, e0
                try:
                    res = self.run_station(z, n, e)
                except Exception as err:
                    print(f"[WARN] {sid} {ts}: DOP-E failed: {err}")
                    continue
                if self.verbose:
                    print(f"[INFO] {sid} {ts}: {int(res.mask().sum())} points with "
                          f"DOP > {self.config.band.dopm}")
                if out.write_azi_dopm:
                    name = f"{sid}_{z.stats.starttime.strftime('%Y%m%dT%H%M%S')}.azi_dopm.asc"
                    res.write_azi_dopm(os.path.join(self.output_folder, name),
                                       hv=out.hv, semi=out.semi, zwout=out.zwout)
                self._pool(sid, res)

    def run(self):
        for i, project in enumerate(self.projects):
            print(f"[INFO] Ellipticity: segment {i + 1}/{len(self.projects)}")
            self.process_segment(project.data_files)
        return self.write_curves()

    def write_curves(self):
        curves = {}
        o, pre = self.config.output, self.config.preprocess
        band = (pre.fmin, pre.fmax) if pre.fmin > 0 and pre.fmax > pre.fmin else None
        for sid, pools in self._hv_pool.items():
            values = [np.concatenate(p) if p else np.empty(0) for p in pools]
            c = hv_statistics(self.ref_freq, values)
            curves[sid] = c
            path = os.path.join(self.output_folder, f"{sid}.hv.txt")
            np.savetxt(path, np.c_[c["freq"], c["n"], c["median"], c["p16"], c["p84"]],
                       fmt="%14.8f %8d %12.6f %12.6f %12.6f",
                       header="freq[Hz] n median_HV p16_HV p84_HV")
            if o.plot:
                self.plot_curve(sid, c, os.path.join(self.output_folder, f"{sid}.hv.png"),
                                values=values, x_axis=o.plot_x, xscale=o.plot_xscale,
                                yscale=o.plot_yscale, dopm=self.config.band.dopm,
                                log_hv=o.log_hv, band=band)
        print(f"[INFO] H/V curves written for {len(curves)} stations in {self.output_folder}")
        return curves

    # frequencies with fewer H/V values are not plotted (their median is not meaningful)
    PLOT_MIN_POINTS = 5
    # grey cloud: at most this many H/V values per frequency (random, reproducible subset)
    PLOT_MAX_CLOUD = 400

    @staticmethod
    def _plain_log_ticks(axes):
        """Log axes labelled 0.02, 0.05, 0.1, 0.2 ... instead of only the powers of ten."""
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        for axis in axes:
            axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())

    @staticmethod
    def plot_curve(sid, c, path, values=None, x_axis="frequency", xscale="log", yscale="log",
                   dopm=None, log_hv=False, band=None):
        """
        H/V curve of one station.

        c       : dict(freq, n, median, p16, p84) from hv_statistics
        values  : optional list (one array per frequency) of every measured H/V -> grey cloud
        x_axis  : "frequency" [Hz] or "period" [s];  xscale / yscale : "log" or "linear"
        log_hv  : plot log10(H/V) (0 = H/V of 1). The y axis is then linear whatever yscale is
                  (the log is already in the values).
        band    : (fmin, fmax) [Hz] of the band-pass applied before DOP-E, or None. Outside it
                  the plot is shaded, and the y limits are fitted to the frequencies inside it.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        period = x_axis == "period"
        ylog_axis = yscale == "log" and not log_hv
        tr = np.log10 if log_hv else np.asarray
        ok = c["n"] >= Ellipticity.PLOT_MIN_POINTS
        if period:
            ok &= c["freq"] > 0
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.set_xscale(xscale)
        ax.set_yscale("log" if ylog_axis else "linear")

        if not ok.any():
            ax.text(0.5, 0.5, f"no frequency with >= {Ellipticity.PLOT_MIN_POINTS} H/V values",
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
                    if v.size > Ellipticity.PLOT_MAX_CLOUD:
                        v = rng.choice(v, Ellipticity.PLOT_MAX_CLOUD, replace=False)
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
        Ellipticity._plain_log_ticks(axes)

        fig.suptitle(sid, fontsize=11)
        ax.grid(True, which="major", alpha=0.35)
        ax.grid(True, which="minor", alpha=0.12)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)
        return path
