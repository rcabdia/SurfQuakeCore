#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dop_filter.py — Degree-Of-Polarization filter for 3-component streams
=====================================================================

Time-frequency polarization filter in the spirit of Schimmel & Gallart (2004, BSSA):

  1. S-transform of Z, N, E                       (wavelet.stransform, port of DOP-E st_4ward)
  2. DOP(t, f) on the DOP-E centre frequencies    (polarization.dop.dop_scan)
  3. weight  w(t, f) = DOP(t, f) ** power   (0 where DOP < dop_min), interpolated to every
     natural frequency bin of the band and tapered at the band edges
  4. weighted S-transform -> inverse              (wavelet.istransform, time-local by default)

The same weight is applied to the three components, so the polarization of what
survives is preserved. The output is band-limited to [f1, f2].

Components: Z/N/E (Z/1/2, Z/Y/X renamed or oriented with the inventory), and already rotated
streams Z/R/T and L/Q/T, which keep their channel codes. The elliptical and linear DOP do not
depend on the rotation; the rayleigh mode needs the vertical, so L/Q/T is analysed in Z/R/T
(inclination from the header) and the weights are applied to the original L/Q/T traces.

DOP window: wlen = 'auto' (default) = wfac x cycle periods at every frequency (see
polarization.dop.dop_window_lengths); a number of samples or wlenf > 0 give the legacy
DOP-E windows.

mode
  rayleigh   : DOP-E elliptical DOP in the vertical plane (+ zdeg/wdeg filters): Rayleigh waves
  elliptical : DOP of the plane of motion: any elliptically polarized signal
  linear     : DOP of the semi-major axis: linearly polarized signals (body waves)

    Please cite : Schimmel & Gallart (BSSA, 2004); Schimmel & Gallart (IEEE TSP, 2005)
                  Schimmel et al. (G-cubed, 2011)
"""
from __future__ import annotations

import numpy as np
from obspy import Stream

from surfquakecore.polarization.dop import (DopSettings, WLEN_AUTO, analysis_frame, dop_scan,
                                            three_component_groups)


def dop_filter_traces(z, n, e, dt, f1, f2, nfreq=50, flog=False, cfg: DopSettings = None,
                      power=1.0, dop_min=0.0, inverse="local", taper=0.1, block=32,
                      verbose=False, targets=None):
    """
    DOP filter of one 3-component record (arrays).

    z, n, e : components on which the DOP is measured (vertical first)
    targets : optional (3, nsamp) components the weights are applied to (default z, n, e).
              The filter is linear and the weight is the same for the 3 components, so the
              DOP can be measured in one frame (e.g. Z/R/T) and applied in another (L/Q/T).

    returns (3 filtered arrays), weights (nsamp, nfreq), centre frequencies (nfreq,)
    """
    from surfquakecore.data_processing.wavelet import (stransform, st_spectrum, istransform,
                                                       st_local_correction)
    cfg = DopSettings(mode="elliptical") if cfg is None else cfg
    if cfg.nocyc > 0 or cfg.mocyc != 0:
        raise ValueError("dop_filter needs the S-transform (cycle); nocyc/mocyc cannot be inverted")
    if inverse not in ("local", "stockwell"):
        raise ValueError("inverse must be 'local' or 'stockwell'")

    sigs = np.vstack([np.asarray(z, float), np.asarray(n, float), np.asarray(e, float)])
    nsamp = sigs.shape[1]
    grid, res, cfg = dop_scan(sigs, dt, f1, f2, nfreq, flog, cfg, keep_vectors=False,
                              verbose=verbose)
    nfft, df = grid["nfft"], grid["df"]

    W = np.where(res["dop"] >= dop_min, res["dop"] ** power, 0.0)
    fc, first = np.unique(grid["fcents"], return_index=True)    # flog may repeat a bin
    Wu = W[:, first]

    # every natural bin of the band, with a Hann ramp at both edges
    ks = np.arange(max(1, int(grid["kcs"][0])), min(int(grid["kcs"][-1]), nfft // 2 - 1) + 1)
    edge = np.ones(len(ks))
    ntap = int(round(taper * len(ks)))
    if ntap > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ntap) + 0.5) / ntap))
        edge[:ntap] *= ramp
        edge[-ntap:] *= ramp[::-1]

    # weight of bin k = linear interpolation between the two closest centre frequencies
    pos = np.interp(ks * df, fc, np.arange(len(fc)))
    j0 = np.floor(pos).astype(int)
    j1 = np.minimum(j0 + 1, len(fc) - 1)
    frac = pos - j0

    if targets is not None:
        targets = np.asarray(targets, float)
        if targets.shape != sigs.shape:
            raise ValueError(f"targets shape {targets.shape} != {sigs.shape}")
        sigs = targets
    full = inverse == "stockwell"
    X = st_spectrum(sigs, dt, nfft)
    y = np.zeros_like(sigs)
    for i0 in range(0, len(ks), block):
        sel = range(i0, min(i0 + block, len(ks)))
        cols = stransform(sigs, dt, cfg.cycle, ks=ks[list(sel)], nfft=nfft, spectrum=X, full=full)
        for i in sel:
            w = ((1.0 - frac[i]) * Wu[:, j0[i]] + frac[i] * Wu[:, j1[i]]) * edge[i]
            if full:                                            # padded part: edge value
                w = np.pad(w, (0, nfft - nsamp), mode="edge")
            cols[int(ks[i])] = cols[int(ks[i])] * w
        y += istransform(cols, dt, cfg.cycle, nfft, nsamp, method=inverse, correct=False)
    if inverse == "local":
        y = st_local_correction(y, ks, cfg.cycle, nfft, nsamp)
    return (y[0], y[1], y[2]), W, grid["fcents"]


def dop_filter_stream(stream: Stream, f1: float, f2: float, inventory=None, *, nfreq: int = 50,
                      flog: bool = False, cycle: float = 3.0, wlen=WLEN_AUTO, wfac: float = 0.5,
                      wlenf: float = 0.0,
                      pw: float = 4.0, nflen: int = 2, ave: bool = False, mode: str = "elliptical",
                      ell: float = 1.0, zdeg: float = 15.0, wdeg: float = 15.0, BB: float = 10.0,
                      power: float = 1.0, dop_min: float = 0.0, inverse: str = "local",
                      taper: float = 0.1, keep_others: bool = True, verbose: bool = False) -> Stream:
    """
    DOP filter of every 3-component sensor in a Stream (stream process `dop_filter`).

    Groups are (net, sta, loc, band+instrument); 1/2, Y/X are renamed to N/E, or oriented
    with the inventory if given. Rotated groups Z/R/T and L/Q/T are filtered as they are and
    keep their channel codes (mode rayleigh on L/Q/T needs stats.inclination or
    stats.geodetic to recover the vertical). Each group is cut to its common time window.
    Traces that are not part of a complete group are returned unchanged (keep_others=True)
    or dropped.

    wlen : 'auto' (default): DOP window = wfac x the S-transform window (cycle periods) at
           every frequency; or a number of samples (legacy). wlenf > 0 overrides both (legacy).

    Cost: one 3x3 eigen-problem per sample and centre frequency, plus one inverse FFT per
    natural bin of the band. For long records cut or decimate first.
    """
    cfg = DopSettings(cycle=cycle, wlen=wlen, wfac=wfac, wlenf=wlenf, pw=pw, nflen=nflen,
                      ave=ave, mode=mode, ell=ell, zdeg=zdeg, wdeg=wdeg, BB=BB)
    cfg.resolve(1.0)                                            # validate mode / wlen early
    groups, others = three_component_groups(stream, inventory=inventory, verbose=verbose)
    out = Stream()
    for group in groups:
        try:
            data = group.data()
            baz, inc = group.header_angles()
            sigs, frame = analysis_frame(data, group.system, baz=baz, inc=inc,
                                         need_vertical=(mode == "rayleigh"))
            filt, W, _ = dop_filter_traces(sigs[0], sigs[1], sigs[2], group[0].stats.delta,
                                           f1, f2, nfreq=nfreq, flog=flog, cfg=cfg, power=power,
                                           dop_min=dop_min, inverse=inverse, taper=taper,
                                           verbose=verbose, targets=data)
        except Exception as err:
            print(f"[WARN] {group.id}: DOP filter failed ({err}); traces unchanged")
            out += Stream(list(group))
            continue
        for tr, data in zip(group, filt):
            tr.data = data
            tr.stats.dop_filter = dict(f1=f1, f2=f2, mode=mode, power=power,
                                       components=group.system, frame=frame,
                                       wlen=cfg.wlen if not cfg.wlenf else f"wlenf={cfg.wlenf:g}")
            out.append(tr)
        if verbose:
            print(f"[INFO] DOP filter {group.id} ({'/'.join(group.system)}): "
                  f"mean weight {W.mean():.3f}")
    if keep_others:
        out += others
    return out
