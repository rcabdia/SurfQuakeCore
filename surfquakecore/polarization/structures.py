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
    wlen: str = "auto"                  # DOP window: auto (wfac x cycle periods) or [samples]
    wfac: float = 0.5                   # auto: fraction of the S-transform window (2 sigma)
    wlenf: float = 0.0                  # legacy: wlen = nint(wlenf*f2/f) (> 0 overrides wlen)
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
    remove_response: bool = False       # remove the instrument response (needs the inventory)
    units: str = "VEL"                  # DISP | VEL | ACC | DEF (output of remove_response)
    pre_filt: str = "auto"              # auto (around f1-f2) | none | "f1,f2,f3,f4" [Hz]
    water_level: float = 60.0           # [dB] (<= 0 = off)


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
    pickle: bool = True                 # <id>.ellip: EllipticityResult to re-plot / re-filter later
    pickle_detail: str = "all"          # all = every attribute of each point | hv = time, freq, DOP, H/V


@dataclass
class EllipticityConfig(BaseDataClass):
    band: EllipticityBand
    dop: DOP
    preprocess: EllipticityPreprocess
    output: EllipticityOutput
