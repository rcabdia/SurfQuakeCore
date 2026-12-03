#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: polarization/structures.py
# Program: surfQuake & ISP
# Purpose: Dataclass structures for the Ellipticity (DOP-E) configuration.
# --------------------------------------------------------------------

from dataclasses import dataclass
from surfquakecore.utils import BaseDataClass


@dataclass
class EllipticityBand(BaseDataClass):
    f1: float                           # [Hz]
    f2: float                           # [Hz]
    nfreq: int = 50                     # number of centre frequencies (DOP-E may alter it)
    flog: bool = False                  # centre frequencies evenly spaced in log10
    dopm: float = 0.7                   # keep (time, freq) points with DOP > dopm
    ell: float = 1.0                    # ... and linearity < ell
    zdeg: float = 15.0                  # max angle plane vs vertical [deg] (>= 90 disables)
    wdeg: float = 15.0                  # semi-major vs horizontal/vertical [deg] (>= 90 disables)


@dataclass
class DOP(BaseDataClass):
    cycle: float = 3.0                  # periods in the 2-sigma width of the S-transform window
    nocyc: float = 0.0                  # alternative: fixed Gaussian, 2*std [s]
    mocyc: float = 0.0                  # alternative: fixed Gaussian, in samples
    wlen: int = 7                       # DOP window [samples]
    wlenf: float = 0.0                  # frequency dependent window: wlen = nint(wlenf*f2/f)
    pow: float = 4.0                    # power of the projection
    nflen: int = 2                      # 2*nflen+1 frequency bins averaged
    ave: bool = False                   # average the spectral matrix instead of the spectra
    med: bool = False                   # moving median of the linearity
    bb: float = 10.0                    # vertical scale factor ("ABVersion")


@dataclass
class EllipticityPreprocess(BaseDataClass):
    fmin: float = 0.0                   # optional band-pass [Hz] (0 = off). Not in DOP-E
    fmax: float = 0.0
    sampling_rate: float = 0.0          # optional resampling [Hz] (0 = off) to speed up
    segment_length: float = 0.0         # cut the records in windows of this length [s] (0 = off)


@dataclass
class EllipticityOutput(BaseDataClass):
    write_azi_dopm: bool = True         # DOP-E ASCII file per station and segment
    hv: bool = True                     # azi_dopm columns: + H/V and |b|/|a|
    semi: bool = False                  # azi_dopm columns: + semi-axes vectors
    zwout: bool = False                 # azi_dopm columns: + measured zdeg / wdeg
    plot: bool = False                  # H/V curve per station (png)
    plot_x: str = "frequency"           # x axis of the plot: frequency [Hz] or period [s]
    plot_xscale: str = "log"            # log or linear
    plot_yscale: str = "log"            # log or linear (H/V from noise is skewed: log suits it)
    log_hv: bool = False                # plot log10(H/V) on a linear y axis (plot_yscale ignored)


@dataclass
class EllipticityConfig(BaseDataClass):
    band: EllipticityBand
    dop: DOP
    preprocess: EllipticityPreprocess
    output: EllipticityOutput
