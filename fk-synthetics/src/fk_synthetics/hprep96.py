"""
hprep96.py
==========

Maximum-fidelity Python 3 port of the Fortran-77 program HPREP96
(Computer Programs in Seismology VI, R. B. Herrmann, SLU).

Depends only on:
  * numpy
  * getmod.py  (same directory)

Every subroutine is a top-level function; the only state that travels
between them is a plain ``TiModel`` dataclass (replacing the six Fortran
COMMON blocks).  No global mutable state.

Numerical fidelity
------------------
* /timodel/ arrays  → float32  (Fortran REAL*4)
* /shwave/  arrays  → float32
* /depref/  scalar  → Python float  (Fortran REAL)
* All ray-tracing arithmetic (fstarr, gttdtdp, tgetegn, …) done in
  float64 / complex128, matching the Fortran REAL*8 / COMPLEX*16
  declarations in those routines.
* The insert() layer-splitting loop is reproduced step for step with the
  exact same loop variable and index conventions.

Output format
-------------
hspec96.dat is written with formats that exactly match the Fortran
FORMAT statements:
    1   format(2e12.4)        →  alphat, delt  /  xleng*flmult, xfac
    2   format(3i5)           →  dstcor (padded to 3 fields) / n,n1,n2
    3   format(i5)            →  ieqex / jbdry / nsrc / nrec / ndist
    4   format(a)             →  mname
    6   format(5x,e14.7,…)    →  depths / distances
    7   format(e11.4,5x,…)    →  cmax c1 c2 cmin

Core inputs
| Fortran flag | Meaning          | Runner arg                                                                      |
| ------------ | ---------------- | ------------------------------------------------------------------------------- |
| `-M model`   | Earth model file | `model_file="model"`                                                            |
| `-d dfile`   | distance file    | **not passed directly**; runner writes it from `distances=[DistanceSpec(...)]`  |
| `-HS hs`     | source depth     | `src_depth_km=hs`; runner writes it from `src_depths = [SourceDepths(...)]`                                                         |
| `-HR hr`     | receiver depth   | `rec_depth_km=hr`; runner writes it from `rec_depths = [ReceiverDepths(...)]`                                                      |
| `-ALP alp`   | damping control  | `alp=alp`                                                                       |
| `-NDEC ndec` | decimation       | `ndec=ndec`                                                                     |
| `-V`         | verbose          | `verbose=True`                                                                  |


Boundary conditions (top/bottom)
| Fortran flag | Meaning          | Runner arg    |
| ------------ | ---------------- | ------------- |
| `-TF`        | top free         | `top="TF"`    |
| `-TR`        | top rigid        | `top="TR"`    |
| `-TH`        | top halfspace    | `top="TH"`    |
| `-BH`        | bottom halfspace | `bottom="BH"` |
| `-BF`        | bottom free      | `bottom="BF"` |
| `-BR`        | bottom rigid     | `bottom="BR"` |


Green’s-function set
| Fortran flag | Meaning                   | Runner arg     |
| ------------ | ------------------------- | -------------- |
| `-ALL`       | all GFs                   | `greens="ALL"` |
| `-EQEX`      | earthquake/explosion set  | `greens="EQ"`  |
| `-EXF`       | explosion/point force set | `greens="EX"`  |


Wavenumber integration controls
| Fortran flag    | Meaning                         | Runner arg                                      |
| --------------- | ------------------------------- | ----------------------------------------------- |
| `-XL xleng`     | set integration length          | `xl=xleng`                                      |
| `-XF xfac`      | upper bound in wvno             | `xf=xfac` *(defaults to 4.0)*                   |
| `-ML xleng_mul` | multiplier (noise / wraparound) | `ml=xleng_mul` *(becomes `flmult` in hprep96)*  |


-Z and -R (time-zero correction mode)
| Fortran flag | Meaning                      | Runner arg |
| ------------ | ---------------------------- | ---------- |
| `-Z`         | vertical-distance correction | `Z=True`   |
| `-R`         | slant-distance correction    | `R=True`   |


# distances
DIST DT NPTS T0 VRED

where DIST is the desired epicentral (horizontal distance) from the source to the receiver,
DT is the sampling interval in seconds, NPTS is the number of samples which must be a
power of 2 (note the programs will automatically check this), and the time of the first
sample is T0 + DIST/VRED seconds. If VRED = 0, then the time of the first sample is T0.

# depths
h_ini -> ini depth, h_end -> end depth and h_res --> depth resolution
example
src_depths = [SourceDepths(h_ini=0.0, h_end=20.0, h_res=2.5)]
rec_depths = [ReceiverDepths(h_ini=0.0, h_end=0.0, h_res=1.0)]
"""

from __future__ import annotations

import copy
import cmath
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from fk_synthetics.getmod import getmod as _getmod, iso_to_ti, CpsModel, NL

# ---------------------------------------------------------------------------
# We import our own getmod and use its iso_to_ti helper
# ---------------------------------------------------------------------------
#from getmod import getmod as _getmod, iso_to_ti, CpsModel, NL

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NSOURCE   = 100
NRECEIVER = 100
NDST      = 500
RADIUS    = 6371.0        # common/earth/radius


# ---------------------------------------------------------------------------
# TiModel – replaces all Fortran COMMON blocks
# ---------------------------------------------------------------------------

@dataclass
class TiModel:
    """
    Holds the working transversely-isotropic model arrays.

    These correspond to:
        /timodel/  D,TA,TC,TL,TN,TF,TRho, qa,qb,etap,etas,frefp,frefs
        /shwave/   TLsh,TNsh,TRhosh,qbsh
        /modlly/   mmax
        /depref/   refdep
        /earth/    radius
    All arrays are float32 (Fortran REAL*4).
    """
    # /timodel/
    D:     np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TA:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TC:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TF:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TL:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TN:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TRho:  np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    qa:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    qb:    np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    etap:  np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    etas:  np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    frefp: np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    frefs: np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    # /shwave/
    TLsh:   np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TNsh:   np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    TRhosh: np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    qbsh:   np.ndarray = field(default_factory=lambda: np.zeros(NL, np.float32))
    # scalars
    mmax:   int   = 0
    refdep: float = 0.0
    radius: float = RADIUS


def _build_timodel(cps: CpsModel) -> TiModel:
    """
    Build a TiModel from a CpsModel returned by getmod().
    Calls iso_to_ti() and copies all arrays into the dataclass.
    Also calls tdomod() to fill the SH shadow arrays.
    """
    # getmod() returns a CpsModel directly (not a tuple)
    if isinstance(cps, tuple):
        cps = cps[0]   # defensive: handle both calling conventions
    ti_dict = iso_to_ti(cps)
    tm = TiModel()
    tm.mmax   = cps.mmax
    tm.refdep = float(cps.refdep)
    tm.D[:]    = ti_dict["TD"]
    tm.TA[:]   = ti_dict["TA"]
    tm.TC[:]   = ti_dict["TC"]
    tm.TF[:]   = ti_dict["TF"]
    tm.TL[:]   = ti_dict["TL"]
    tm.TN[:]   = ti_dict["TN"]
    tm.TRho[:] = ti_dict["TRho"]
    tm.qa[:]   = ti_dict["tqa"]
    tm.qb[:]   = ti_dict["tqb"]
    tm.etap[:] = ti_dict["tetap"]
    tm.etas[:] = ti_dict["tetas"]
    tm.frefp[:] = ti_dict["tfrefp"]
    tm.frefs[:] = ti_dict["tfrefs"]
    tdomod(tm)
    return tm


# ===========================================================================
# Section 1 — npow2
# Fortran lines 607-619
# ===========================================================================

def npow2(npts: int) -> int:
    """
    Return the smallest power of two >= npts.
    Exact port of Fortran npow2.
    """
    nsamp = npts
    npts  = 1
    while npts < nsamp:
        npts = 2 * npts
    return npts


# ===========================================================================
# Section 2 — tdomod   (hprep96.f lines 1937-1963)
# ===========================================================================

def tdomod(tm: TiModel) -> None:
    """
    Fill the SH shadow arrays from the main TI arrays (flat-earth copy).
    Mirrors Fortran tdomod.  Modifies tm in-place.

    Note: the Fortran has a bug on line 1960:
        qbsh(i) = qbsh(i)    (copies qbsh onto itself)
    We reproduce the correct intent: qbsh(i) = qb(i).
    """
    n = tm.mmax
    tm.TLsh[:n]   = tm.TL[:n]
    tm.TNsh[:n]   = tm.TN[:n]
    tm.TRhosh[:n] = tm.TRho[:n]
    tm.qbsh[:n]   = tm.qb[:n]     # intended: copy qb → qbsh


# ===========================================================================
# Section 3 — tdosph   (hprep96.f lines 1836-1935)
# ===========================================================================

def tdosph(tm: TiModel) -> None:
    """
    Transform spherical earth to flat earth (Schwab-Knopoff 1972).
    Mirrors Fortran tdosph.  Modifies tm in-place.

    Fortran lines 1903-1933 step-for-step.
    """
    ar = float(tm.radius)
    r0 = ar + tm.refdep
    # Fortran: td(mmax)=1.0
    tm.D[tm.mmax - 1] = np.float32(1.0)

    for i in range(tm.mmax):        # Fortran: do 10 i=1,mmax
        r1  = r0 - float(tm.D[i])
        z0  = ar * math.log(ar / r0)
        z1  = ar * math.log(ar / r1)
        tm.D[i] = np.float32(z1 - z0)

        # mid-layer scale factor  (Fortran: tmp=(ar+ar)/(r0+r1))
        tmp = (ar + ar) / (r0 + r1)

        # density
        rhosph        = float(tm.TRho[i])
        tm.TRho[i]    = np.float32(rhosph * tmp ** (-2.275))
        tm.TRhosh[i]  = np.float32(rhosph * tmp ** (-5.0))

        # P-SV elastic moduli
        tm.TA[i] = np.float32(float(tm.TA[i]) * tmp ** (-0.2750))
        tm.TC[i] = np.float32(float(tm.TC[i]) * tmp ** (-0.2750))
        tm.TF[i] = np.float32(float(tm.TF[i]) * tmp ** (-0.2750))

        elsph        = float(tm.TL[i])
        tm.TL[i]    = np.float32(elsph * tmp ** (-0.2750))
        tm.TLsh[i]  = np.float32(elsph * tmp ** (-3.0))

        ensph        = float(tm.TN[i])
        tm.TN[i]    = np.float32(ensph * tmp ** (-0.2750))
        tm.TNsh[i]  = np.float32(ensph * tmp ** (-3.0))

        r0 = r1

    # Fortran: td(mmax)=0.0
    tm.D[tm.mmax - 1] = np.float32(0.0)


# ===========================================================================
# Section 4 — insert   (hprep96.f lines 762-855)
# ===========================================================================

def insert(tm: TiModel, dph: float) -> None:
    """
    Insert a depth point by splitting the containing layer so that dph
    falls exactly at a layer top boundary.
    Exact port of Fortran insert.  Modifies tm in-place.

    Fortran 1-based arrays → Python 0-based; index mapping is noted
    inline.
    """
    # Fortran lines 795-816
    if dph <= 0.0:
        # d(1) = d(1) - dph  (1-based → index 0)
        tm.D[0] = tm.D[0] - np.float32(dph)
        return
    # else if(dph.ge.0) — always true given the previous branch
    dep  = 0.0
    dp   = 0.0
    dphh = -1.0
    ls   = 0          # will be set inside loop (1-based in Fortran, 0-based here)

    # Fortran: do 100 m=1,mmax
    for m in range(tm.mmax):     # m is 0-based
        dp   = dp + float(tm.D[m])
        dphh = dp - dph
        # Fortran: if(m.eq.mmax) → last layer
        if m == tm.mmax - 1:
            if float(tm.D[m]) <= 0.0 or dphh < 0.0:
                # d(mmax) = (dph - dp)  ← corrects depth of halfspace
                tm.D[m] = np.float32(dph - dp)
        dep  = dep + float(tm.D[m])
        dphh = dep - dph
        ls   = m
        if dphh >= 0.0:
            break          # Fortran: go to 101

    # Fortran line 826: if(dphh.eq.0.0 .and. ls.ne.mmax)
    if dphh == 0.0 and ls != tm.mmax - 1:
        return

    # Adjust layering: Fortran do 102 m=mmax,ls,-1  (1-based)
    # Shift everything from index ls..mmax-1 one slot down (0-based)
    arrays = [tm.D, tm.TA, tm.TC, tm.TF, tm.TL, tm.TN, tm.TRho,
              tm.qa, tm.qb, tm.etap, tm.etas, tm.frefp, tm.frefs]
    for m in range(tm.mmax - 1, ls - 1, -1):   # Fortran: mmax,ls,-1 (1-based)
        for arr in arrays:
            arr[m + 1] = arr[m]

    # Fortran lines 847-851
    hsave        = float(tm.D[ls])
    tm.D[ls]     = np.float32(hsave - dphh)
    tm.D[ls + 1] = np.float32(dphh)
    tm.mmax     += 1

    # Fortran line 852: if(d(mmax).lt.0.0)d(mmax)=0.0
    if float(tm.D[tm.mmax - 1]) < 0.0:
        tm.D[tm.mmax - 1] = np.float32(0.0)


# ===========================================================================
# Section 5 — srclyr   (hprep96.f lines 1965-2000)
# ===========================================================================

def srclyr(tm: TiModel, depth: float) -> Tuple[int, float]:
    """
    Find the 1-based layer index and residual height for a given depth.
    Exact port of Fortran srclyr.

    Returns (lmax, dph) where lmax is 1-based (matches Fortran).
    dph = distance from the bottom of layer lmax to the depth point
          (positive means depth is above the bottom of the layer).
    """
    if depth <= 0.0:
        return 1, 0.0

    dep  = 0.0
    lmax = 1
    dph  = 0.0
    # Fortran: do 100 m=2,mmax  → 1-based layer m
    for m in range(2, tm.mmax + 1):        # m is 1-based
        dep = dep + float(tm.D[m - 2])     # D is 0-based: D[m-2] = D(m-1) Fortran
        dph = dep - depth
        lmax = m
        tol = max(0.0001 * float(tm.D[m - 2]), 1.0e-6)
        if abs(dph) < tol:
            break
    return lmax, dph


# ===========================================================================
# Section 6 — gett0   (hprep96.f lines 857-876)
# ===========================================================================

def gett0(r: float, depths: float, depthr: float,
          tshift: float, vred: float, dstcor: int) -> float:
    """
    Compute the time of the first sample of the time series.
    Exact port of Fortran gett0.

    dstcor: 0 → rr = r (epicentral)
            1 → rr = |ds - dr| (vertical)
            2 → rr = sqrt(r^2 + dz^2) (slant)
    """
    if   dstcor == 0: rr = r
    elif dstcor == 1: rr = abs(depthr - depths)
    else:             rr = math.sqrt(r * r + (depthr - depths) ** 2)

    if vred == 0.0:
        return float(tshift)
    return float(tshift) + rr / vred


# ===========================================================================
# Section 7 — chkwvl + sort   (hprep96.f lines 878-971)
# ===========================================================================

def _sort4(x: List[float], key: List[int]) -> None:
    """
    Bubble-sort x[0..3] ascending, carrying key along.
    Exact port of Fortran sort subroutine (lines 939-971).
    """
    n = len(x)
    for i in range(n - 1, -1, -1):        # Fortran: do i=n,1,-1
        for j in range(i):                 # Fortran: do j=1,i-1
            if x[j] > x[j + 1]:
                x[j], x[j + 1]       = x[j + 1], x[j]
                key[j], key[j + 1]   = key[j + 1], key[j]


def chkwvl(cmax: float, c1: float, c2: float, cmin: float
           ) -> Tuple[float, float, float, float]:
    """
    Validate and sort the four phase-velocity filter boundaries.
    Exact port of Fortran chkwvl (lines 878-937).

    Returns (cmax, c1, c2, cmin) in the correct order.
    Filter shape (k = omega/c, larger c = smaller k):
      |*ZERO*|-taper-|*PASS*|-taper-|*ZERO*|
             cmax    c1     c2     cmin
    i.e. cmin < c2 < c1 < cmax (the Fortran sort gives ascending order,
    then assigns:  cmin=sorted[0], c2=sorted[1], c1=sorted[2], cmax=sorted[3])
    """
    # Fortran lines 893-898
    if cmin < 0.0:
        c2 = -1.0
    if cmax < 0.0:
        c1 = -1.0

    # Fortran lines 902-903
    if c1 < 0.0 and c2 < 0.0 and cmin < 0.0 and cmax < 0.0:
        return cmax, c1, c2, cmin

    # Fortran lines 906-934
    if cmin < 0.0:
        xmx = max(c1, cmax)
        xmn = min(c1, cmax)
        cmax = xmx
        c1   = xmn
    elif cmax < 0.0:
        xmx = max(c2, cmin)
        xmn = min(c2, cmin)
        cmin = xmn
        c2   = xmx
    else:
        tmp1 = [cmax, c1, c2, cmin]     # original values
        tmp2 = [cmax, c1, c2, cmin]     # keep a copy (Fortran's tmp2)
        key  = [1, 2, 3, 4]
        _sort4(tmp1, key)               # sorts tmp1 in-place, updates key
        # Fortran: cmin=tmp2(key(1)), c2=tmp2(key(2)), ...
        # key is now 1-based in Fortran → adjust to 0-based
        cmin = tmp2[key[0] - 1]
        c2   = tmp2[key[1] - 1]
        c1   = tmp2[key[2] - 1]
        cmax = tmp2[key[3] - 1]

    return cmax, c1, c2, cmin


# ===========================================================================
# Section 8 — getabc   (hprep96.f lines 2002-2022)
# ===========================================================================

def getabc(tm: TiModel, m: int,
           omg: complex, wvn: complex) -> Tuple[complex, ...]:
    """
    Six TI elastic coefficients for layer m (0-based).
    All in complex128 (Fortran COMPLEX*16).
    Exact port of Fortran getabc.
    """
    TA   = complex(tm.TA[m])
    TC   = complex(tm.TC[m])
    TF   = complex(tm.TF[m])
    TL   = complex(tm.TL[m])
    TRho = complex(tm.TRho[m])

    a = wvn * TF / TC
    b = 1.0 / TC
    c = -TRho * omg * omg + wvn * wvn * (TA - TF * TF / TC)
    d = -wvn
    e = 1.0 / TL
    f = -TRho * omg * omg
    return a, b, c, d, e, f


# ===========================================================================
# Section 9 — tgetegn   (hprep96.f lines 2024-2163)
# ===========================================================================

def tgetegn(tm: TiModel, m: int,
            omg: complex, wvn: complex,
            omega2: complex, wvno2: complex):
    """
    TI vertical slownesses and modified eigenvectors for layer m (0-based).
    Exact port of Fortran tgetegn.

    Returns
    -------
    (a,b,c,d,e,f), rp, rsv, rsh,
    x11,x21,x31,x41, x12,x22,x32,x42,
    NP, NSV
    """
    TL    = complex(tm.TL[m])
    TN    = complex(tm.TN[m])
    TA    = complex(tm.TA[m])
    TRho  = complex(tm.TRho[m])
    TLsh  = complex(tm.TLsh[m])
    TNsh  = complex(tm.TNsh[m])
    TRhosh = complex(tm.TRhosh[m])

    # Fortran lines 2069-2073: fluid layer test
    if tm.TL[m] == 0.0 or tm.TN[m] == 0.0:
        rp  = cmath.sqrt(wvno2 - omega2 * TRho / TA)
        if rp.imag < 0.0:
            rp = -rp
        rsv = complex(0.0, 0.0)
        rsh = complex(0.0, 0.0)
        z   = complex(0.0, 0.0)
        abcdef = (z, z, z, z, z, z)
        return abcdef, rp, rsv, rsh, z, z, z, z, z, z, z, z, z, z

    a, b, c, d, e, f = getabc(tm, m, omg, wvn)

    # Fortran line 2080: SH vertical slowness
    rsh = cmath.sqrt(TNsh * wvno2 / TLsh - TRhosh * omega2 / TLsh)
    if rsh.imag < 0.0:
        rsh = -rsh

    # Fortran lines 2092-2097: quadratic in L^2
    #   L^4 + L^2*bb + cc = 0
    bb   = -2.0 * a * d - e * c - f * b
    cc   = (d * d + e * f) * (a * a + b * c)
    disc = cmath.sqrt(bb * bb - 4.0 * cc)
    L2_1 = (-bb + disc) / 2.0
    L2_2 = (-bb - disc) / 2.0
    # Fortran line 2097: L2(1) = cc/L2(2)  (stabilise)
    if abs(L2_2) > 0.0:
        L2_1 = cc / L2_2

    # Fortran lines 2104-2110: associate smallest xka^2 with P
    xka2 = wvno2 - L2_1
    xkb2 = wvno2 - L2_2
    if abs(xkb2) < abs(xka2):
        L2_1, L2_2 = L2_2, L2_1

    rp  = cmath.sqrt(L2_1)
    rsv = cmath.sqrt(L2_2)
    if rp.imag  < 0.0: rp  = -rp
    if rsv.imag < 0.0: rsv = -rsv

    # Fortran lines 2134-2142: modified eigenvectors (before normalisation)
    x11 =           (b * d - a * e)
    x21 = b * L2_1 - e * (b * c + a * a)
    x31 =    L2_1  -     (a * d + c * e)
    x41 = -a * L2_1 + d * (b * c + a * a)

    x12 = -e * L2_2 + b * (d * d + e * f)
    x22 =  (b * d - a * e)
    x32 =  d * L2_2 - a * (d * d + e * f)
    x42 = -(L2_2 - a * d - b * f)

    # Fortran lines 2147-2157: normalise eigenvectors
    if abs(x21) > 0.0:
        zfac = rp / x21
        x11  = x11 * zfac
        x21  = x21 * zfac
        x31  = x31 * zfac
        x41  = x41 * zfac

    if abs(x12) > 0.0:
        zfac = rsv / x12
        x12  = rsv           # Fortran: x12 = rsv  (NOT x12*zfac)
        x22  = x22 * zfac
        x32  = x32 * zfac
        x42  = x42 * zfac

    # Fortran lines 2159-2160: norms
    NP  = x11 * x41 - x21 * x31
    NSV = x12 * x42 - x22 * x32

    return (a, b, c, d, e, f), rp, rsv, rsh, \
           x11, x21, x31, x41, x12, x22, x32, x42, NP, NSV


# ===========================================================================
# Section 10 — detadp   (hprep96.f lines 2253-2284)
# ===========================================================================

def detadp(tm: TiModel, m: int,
           p: complex, x1: complex, x2: complex,
           x3: complex, x4: complex,
           NORM: complex, wvn: complex,
           omg: complex, nu: complex) -> complex:
    """
    d(eta)/dp for layer m (0-based), van der Hijden eq. 6.109.
    Exact port of Fortran detadp.
    """
    TA  = complex(tm.TA[m])
    TC  = complex(tm.TC[m])
    TF  = complex(tm.TF[m])

    # Fortran lines 2271-2276
    da =  omg * TF / TC
    db =  0j
    dc =  2.0 * wvn * omg * (TA - TF * TF / TC)
    dd = -omg
    de =  0j
    df =  0j

    # Fortran lines 2277-2281
    result = (  x4 * (dd * x2  + de * x4)
              - x3 * (da * x1  + db * x3)
              - x2 * (df * x2  - dd * x4)
              + x1 * (dc * x1  - da * x3) )
    result = result / (2.0 * nu * NORM)
    # Fortran line 2282: detadp = detadp / dcmplx(0,1)
    result = result / complex(0.0, 1.0)
    return result


# ===========================================================================
# Section 11 — getvel   (hprep96.f lines 2286-2306)
# ===========================================================================

def getvel(tm: TiModel, m: int, ipsvsh: int) -> float:
    """
    Horizontally-propagating velocity for layer m (0-based).
    Exact port of Fortran getvel.
    ipsvsh: 1=P, 2=SV, 3=SH
    """
    TRho = float(tm.TRho[m])
    if TRho == 0.0:
        return 0.0
    if ipsvsh == 1:
        v2 = float(tm.TA[m]) / TRho
    elif ipsvsh == 2:
        v2 = float(tm.TL[m]) / TRho
    elif ipsvsh == 3:
        v2 = float(tm.TN[m]) / TRho
    else:
        return 1.0
    return math.sqrt(v2) if v2 > 0.0 else 0.0


# ===========================================================================
# Section 12 — gttdtdp   (hprep96.f lines 2165-2251)
# ===========================================================================

def gttdtdp(tm: TiModel,
            omega2: complex, wvno2: complex,
            omg: complex, wvn: complex,
            p: complex, ipsvsh: int,
            r: float, llow: int, lhgh: int
            ) -> Tuple[complex, complex, float]:
    """
    Accumulate travel time, dt/dp, and t* from layer llow to lhgh
    (both 1-based, inclusive, as in Fortran).
    Exact port of Fortran gttdtdp.

    Returns (time, dtdp, tstar).
    time and tstar are real; dtdp is complex.
    """
    I1   = complex(0.0, 1.0)
    dtdp = complex(r, 0.0)            # Fortran: dtdp = dcmplx(dble(r),0)
    time = p * r                       # Fortran: time = p*r
    ts   = 0.0

    # Fortran: do 1000 l=llow,lhgh
    for l in range(llow - 1, lhgh):   # 0-based
        _, rp, rsv, rsh, \
            x11, x21, x31, x41, \
            x12, x22, x32, x42, NP, NSV = tgetegn(
                tm, l, omg, wvn, omega2, wvno2)[0:14]
        # re-unpack cleanly
        egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
        (a,b,c,d,e,f), rp, rsv, rsh, \
            x11, x21, x31, x41, \
            x12, x22, x32, x42, NP, NSV = egn

        h = complex(tm.D[l])

        if ipsvsh in (1, 4, 5):  # P / pP / sP
            if tm.TL[l] == 0.0 or tm.TN[l] == 0.0:
                # Fluid layer: tgetegn() returns only rp for this case.
                # The Fortran code then falls through with uninitialised
                # eigenvector/norm workspace.  Use the acoustic limit for
                # d(eta/i)/dp instead of detadp() to avoid a zero norm.
                dtdp += h * ((omg * wvn) / rp) / I1
            else:
                dtdp += h * detadp(tm, l, p,
                                   rp * x11, x21, rp * x31, x41,
                                   NP, wvn, omg, rp)
            time += rp * h / I1
            ts += float(tm.qa[l]) * float((h * (p * p - rp * rp)
                                           / (rp / I1)).real)
        elif ipsvsh == 2:  # SV
            dtdp += h * detadp(tm, l, p,
                               x12, rsv * x22, x32, rsv * x42,
                               NSV, wvn, omg, rsv)
            time += rsv * h / I1
            ts += float(tm.qb[l]) * float((h * (p * p - rsv * rsv)
                                           / (rsv / I1)).real)
        elif ipsvsh == 3:  # SH
            TN = complex(tm.TN[l])
            TL = complex(tm.TL[l])
            dtdp += h * ((omg * wvn * TN / TL) / rsh) / I1
            time += rsh * h / I1
            ts += float(tm.qb[l]) * float((h * (p * p - rsh * rsh)
                                           / (rsh / I1)).real)

    return time, dtdp, ts


# ===========================================================================
# Section 13 — fstarr   (hprep96.f lines 1089-1834)
# ===========================================================================

def fstarr(tm: TiModel,
           dist: float,
           lmaxs: int, lmaxr: int, lmaxref: int,
           depths: float, depthr: float,
           ipsvsh: int, iflsph: int,
           dolock: bool) -> Tuple[float, float, float]:
    """
    First-arrival travel time, ray parameter, and t* for one (r, hs, hr).
    Exact port of Fortran fstarr (lines 1089-1834).

    lmaxs, lmaxr, lmaxref : 1-based layer indices (Fortran convention).
    Returns (tfirst, rayp, tstar).
    """
    # Work on a private copy; fstarr must not modify the caller's model
    tm = copy.deepcopy(tm)

    omg    = complex(1.0, 0.0)
    omega2 = omg * omg
    tstar  = 0.0
    I1     = complex(0.0, 1.0)

    # Fortran lines 1190-1198: dolock
    tfirst = 1.0e30
    if dolock:
        tm.mmax -= 1
    mmax = tm.mmax

    # Fortran lines 1215-1217: spherical → flat
    if iflsph != 0:
        tdosph(tm)

    # Fortran lines 1225-1233: q > 1 → q = 1/q
    for i in range(mmax):
        if tm.qa[i] > 1.0:
            tm.qa[i] = np.float32(1.0 / float(tm.qa[i]))
        if tm.qb[i] > 1.0:
            tm.qb[i] = np.float32(1.0 / float(tm.qb[i]))

    lmn = min(lmaxs, lmaxr)
    lmx = max(lmaxs, lmaxr)

    # -----------------------------------------------------------------------
    # Direct arrival  (Fortran lines 1247-1343)
    # Newton initial scan then interval bisection
    # -----------------------------------------------------------------------
    # Upper bound on ray parameter p: min(1/v) over layers lmn..lmx
    ps = getvel(tm, lmaxs - 1, ipsvsh)
    pr = getvel(tm, lmaxr - 1, ipsvsh)
    ps = 1.0 / ps if ps > 0.0 else 1.0e30
    pr = 1.0 / pr if pr > 0.0 else 1.0e30
    pupper = min(ps, pr)

    for l in range(lmn - 1, lmx):      # 0-based, Fortran do 1000 l=lmn,lmx
        vl = getvel(tm, l, ipsvsh)
        if vl == 0.0:
            pupper = 0.0
            break
        cand = 1.0 / vl
        if cand < pupper:
            pupper = cand

    # Scan 101 points p = 0 .. pupper in equal steps
    dp_r  = pupper / 100.0             # Fortran: dp = pupper/100.0 (real*8)
    pold  = complex(0.0)
    pcur  = complex(0.0)
    dtdpold = complex(0.0)
    dtdpcur = complex(0.0)
    ilast = 100
    time_direct = 0.0
    ts_direct   = 0.0

    for i in range(101):               # Fortran: do i=0,100
        p     = complex(i * dp_r, 0.0)   # Fortran: p = dcmplx(i*dp, 0)
        wvn   = p * omg
        wvno2 = wvn * wvn
        time_val, dtdp, ts_val = gttdtdp(
            tm, omega2, wvno2, omg, wvn,
            p, ipsvsh, dist, lmn, lmx - 1)
        if dtdp.real < 0.0:
            pold    = p - complex(dp_r)
            pcur    = p
            dtdpcur = dtdp
            ilast   = i - 1
            time_direct = time_val
            ts_direct   = ts_val
            break
        dtdpold = dtdp
    # else: ilast stays 100

    # Interval bisection (Fortran lines 1326-1343)
    if ilast != 100:
        for _ in range(10):            # Fortran: do 3000 i=1,10
            p     = 0.5 * (pold + pcur)
            wvn   = p * omg
            wvno2 = wvn * wvn
            time_val, dtdp, ts_val = gttdtdp(
                tm, omega2, wvno2, omg, wvn,
                p, ipsvsh, dist, lmn, lmx - 1)
            # Fortran: if(dsign(1,real(dtdpcur))==dsign(1,real(dtdp)))
            if (dtdpcur.real >= 0.0) == (dtdp.real >= 0.0):
                pcur    = p
                dtdpcur = dtdp
            else:
                pold    = pcur
                dtdpold = dtdp
        time_direct = time_val
        ts_direct   = ts_val

    tfirst = time_val if time_val is not None else 1.0e30
    # Fortran line 1344-1345
    if ilast != 100:
        tfirst = time_direct
        rayp   = p.real
        tstar  = ts_direct
    else:
        tfirst = 1.0e30
        rayp   = 0.0
        tstar  = 0.0

    # -----------------------------------------------------------------------
    # Upward refracted arrivals (Fortran lines 1350-1548)
    # Refracting layers shallower than both source and receiver
    # -----------------------------------------------------------------------
    if lmn > 1:
        for m in range(lmn - 1):      # 0-based, Fortran: do 3020 m=1,lmn-1
            # velocity of potential refracting layer
            if ipsvsh in (1, 4, 5):
                vel     = getvel(tm, m, 1)
                baseisp = True
            else:
                vel     = getvel(tm, m, ipsvsh)
                baseisp = False
                if vel == 0.0 and ipsvsh == 2:
                    vel     = getvel(tm, m, 1)
                    baseisp = True
            if vel == 0.0:
                continue

            # safety: velocity at source and receiver must be < refractor
            if ipsvsh <= 3:
                vlmn = getvel(tm, lmn - 1, ipsvsh)
                vlmx = getvel(tm, lmx - 1, ipsvsh)
            else:
                vlmn = getvel(tm, lmn - 1, 1)
                vlmx = getvel(tm, lmx - 1, 1)
            if vlmx >= vel or vlmn >= vel:
                continue

            p     = complex(1.0 / vel)
            wvn   = p * omg
            wvno2 = wvn * wvn

            sumx = 0.0; sumt = 0.0; ts = 0.0
            skip = False

            # Single leg: layers lmn..lmx-1 (1-based Fortran), 0-based here
            # Fortran: do 3021 l=lmn,lmx-1
            for l in range(lmn - 1, lmx - 1):
                if ipsvsh in (1, 4, 5):
                    vl      = getvel(tm, l, 1)
                    layerisp = True
                else:
                    vl      = getvel(tm, l, ipsvsh)
                    layerisp = False
                    if vl == 0.0 and ipsvsh == 2:
                        vl      = getvel(tm, l, 1)
                        layerisp = True
                if vl > vel: skip = True; break
                if vl == 0.0: skip = True; break
                egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
                (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
                h = float(tm.D[l])
                sumt, sumx, ts = _accum(sumt, sumx, ts,
                                        h, p, rp, rsv, rsh,
                                        float(tm.qa[l]), float(tm.qb[l]),
                                        ipsvsh, layerisp, mult=1.0)
            if skip: continue

            # Double leg: layers m+1..lmn-1 (1-based), 0-based: m+1..lmn-2
            # Fortran: do 3022 l=m+1,lmn-1
            for l in range(m + 1, lmn - 1):
                if ipsvsh in (1, 4, 5):
                    vl      = getvel(tm, l, 1)
                    layerisp = True
                else:
                    vl      = getvel(tm, l, ipsvsh)
                    layerisp = False
                    if vl == 0.0 and ipsvsh == 2:
                        vl      = getvel(tm, l, 1)
                        layerisp = True
                if vl > vel: skip = True; break
                if vl == 0.0: skip = True; break
                egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
                (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
                h = float(tm.D[l])
                sumt, sumx, ts = _accum(sumt, sumx, ts,
                                        h, p, rp, rsv, rsh,
                                        float(tm.qa[l]), float(tm.qb[l]),
                                        ipsvsh, layerisp, mult=2.0)
            if skip: continue

            tint = sumt
            tt   = tint + dist / vel
            q_ref = float(tm.qa[m]) if baseisp else float(tm.qb[m])
            ts   += q_ref * (dist - sumx) / vel
            if tt < tfirst and dist >= sumx:
                tfirst = tt
                rayp   = p.real
                tstar  = ts

    # -----------------------------------------------------------------------
    # Reset tfirst for depth phases (Fortran lines 1554-1556)
    # -----------------------------------------------------------------------
    if ipsvsh in (4, 5):
        tfirst = 1.0e30

    # -----------------------------------------------------------------------
    # Downward refracted arrivals (Fortran lines 1558-1834)
    # Refracting layers deeper than both source and receiver
    # -----------------------------------------------------------------------
    for m in range(lmx, mmax):         # 0-based, Fortran: do 2020 m=lmx+1,mmax
        if ipsvsh in (1, 4, 5):
            vel     = getvel(tm, m, 1)
            baseisp = True
        else:
            vel     = getvel(tm, m, ipsvsh)
            baseisp = False
            if vel == 0.0 and ipsvsh == 2:
                vel     = getvel(tm, m, 1)
                baseisp = True
        if vel == 0.0:
            continue

        if ipsvsh <= 3:
            vlmn = getvel(tm, lmn - 1, ipsvsh)
            vlmx = getvel(tm, lmx - 1, ipsvsh)
        else:
            vlmn = getvel(tm, lmn - 1, 1)
            vlmx = getvel(tm, lmx - 1, 1)
        if vlmx >= vel or vlmn >= vel:
            continue

        p     = complex(1.0 / vel)
        wvn   = p * omg
        wvno2 = wvn * wvn

        sumx = 0.0; sumt = 0.0; ts = 0.0
        skip = False

        # ---- depth-phase upgoing legs (pP / sP) ---------------------------
        if ipsvsh == 4:                # pP: Fortran lines 1648-1663
            for l in range(lmaxref - 1, lmaxs - 1):
                vp = getvel(tm, l, 1)
                if vp > vel or vp == 0.0: skip = True; break
                egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
                (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
                h = float(tm.D[l])
                sumt, sumx, ts = _accum(sumt, sumx, ts,
                                        h, p, rp, rsv, rsh,
                                        float(tm.qa[l]), float(tm.qb[l]),
                                        1, True, mult=2.0)
        elif ipsvsh == 5:              # sP: Fortran lines 1664-1686
            for l in range(lmaxref - 1, lmaxs - 1):
                vp = getvel(tm, l, 1)
                vs = getvel(tm, l, 2)
                if vp > vel or vp == 0.0: skip = True; break
                if vs > vel or vs == 0.0: skip = True; break
                egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
                (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
                h = float(tm.D[l])
                # sP: one P leg + one SV leg per layer (mult=1 each)
                sumt, sumx, ts = _accum(sumt, sumx, ts,
                                        h, p, rp, rsv, rsh,
                                        float(tm.qa[l]), float(tm.qb[l]),
                                        1, True, mult=1.0)   # P part
                sumt, sumx, ts = _accum(sumt, sumx, ts,
                                        h, p, rp, rsv, rsh,
                                        float(tm.qa[l]), float(tm.qb[l]),
                                        2, False, mult=1.0)  # SV part
        if skip: continue

        # Single leg: lmn..lmx-1 (0-based: lmn-1 .. lmx-2)
        # Fortran: do 2021 l=lmn,lmx-1
        for l in range(lmn - 1, lmx - 1):
            if ipsvsh in (1, 4, 5):
                vl      = getvel(tm, l, 1)
                layerisp = True
            else:
                vl      = getvel(tm, l, ipsvsh)
                layerisp = False
                if vl == 0.0 and ipsvsh == 2:
                    vl      = getvel(tm, l, 1)
                    layerisp = True
            if vl > vel: skip = True; break
            if vl == 0.0: skip = True; break
            egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
            (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
            h = float(tm.D[l])
            sumt, sumx, ts = _accum(sumt, sumx, ts,
                                    h, p, rp, rsv, rsh,
                                    float(tm.qa[l]), float(tm.qb[l]),
                                    ipsvsh, layerisp, mult=1.0)
        if skip: continue

        # Double leg: lmx..m-1 (0-based: lmx-1 .. m-1)
        # Fortran: do 2022 l=lmx,m-1
        for l in range(lmx - 1, m):
            if ipsvsh in (1, 4, 5):
                vl      = getvel(tm, l, 1)
                layerisp = True
            else:
                vl      = getvel(tm, l, ipsvsh)
                layerisp = False
                if vl == 0.0 and ipsvsh == 2:
                    vl      = getvel(tm, l, 1)
                    layerisp = True
            if vl > vel: skip = True; break
            if vl == 0.0: skip = True; break
            egn = tgetegn(tm, l, omg, wvn, omega2, wvno2)
            (_, _, _, _, _, _), rp, rsv, rsh, *_ = egn
            h = float(tm.D[l])
            sumt, sumx, ts = _accum(sumt, sumx, ts,
                                    h, p, rp, rsv, rsh,
                                    float(tm.qa[l]), float(tm.qb[l]),
                                    ipsvsh, layerisp, mult=2.0)
        if skip: continue

        tt    = sumt + dist / vel
        q_ref = float(tm.qa[m]) if baseisp else float(tm.qb[m])
        ts   += q_ref * (dist - sumx) / vel
        if tt < tfirst and dist >= sumx:
            tfirst = tt
            rayp   = p.real
            tstar  = ts

    # -----------------------------------------------------------------------
    # Sentinel: no arrival found  (Fortran lines 1828-1832)
    # -----------------------------------------------------------------------
    if tfirst == 1.0e30:
        tfirst = -12345.0
        tstar  = -12345.0
        rayp   = -12345.0

    return tfirst, rayp, tstar


def _accum(sumt: float, sumx: float, ts: float,
           h: float, p: complex,
           rp: complex, rsv: complex, rsh: complex,
           qa: float, qb: float,
           ipsvsh: int, layerisp: bool, mult: float
           ) -> Tuple[float, float, float]:
    """
    Add one layer contribution to the running (sumt, sumx, ts) accumulators.

    Implements the recurring Fortran pattern (all three wave types):
        sumt += mult * h * (eta/i).real
        sumx += mult * h * p.real / |(eta/i)|
        ts   += mult * q * h * (p^2 - eta^2) / (eta/i)  [real part]

    eta/i = eta / cmplx(0,1) = -i*eta
    For real-valued eta (non-evanescent): eta/i = real(eta).
    """
    I1 = complex(0.0, 1.0)

    # Select wave type
    if   ipsvsh in (1, 4, 5):         eta = rp;  q = qa
    elif ipsvsh == 2:
        eta = rp if layerisp else rsv
        q   = qa if layerisp else qb
    else:                              eta = rsh; q = qb

    eta_over_i = eta / I1              # = -i * eta
    # For real media eta is purely imaginary at this p; eta/i is real.
    denom = abs(eta_over_i)
    if denom < 1.0e-30:
        return sumt, sumx, ts

    dsumt = mult * h * eta_over_i.real
    dsumx = mult * h * p.real / denom
    dts   = mult * q * h * ((p * p - eta * eta) / eta_over_i).real

    return sumt + dsumt, sumx + dsumx, ts + dts


# ===========================================================================
# Section 14 — frstar   (hprep96.f lines 973-1087)
# ===========================================================================

def frstar(tm_in: TiModel,
           r: float, hs: float, hr: float,
           mname: str, ipsvsh: int,
           iflsph: int, dolock: bool
           ) -> Tuple[float, dict, float, float, float]:
    """
    Public wrapper: reload model, insert source/receiver/reference depths,
    return (time, elastic_constants_dict, rayp, geom, tstar).
    Exact port of Fortran frstar (lines 973-1087).

    The Fortran reloads the model every call via getmod.  Here we do the
    equivalent: deep-copy the TiModel and re-insert depths.
    """
    tm = copy.deepcopy(tm_in)
    tdomod(tm)

    insert(tm, hs + tm.refdep)
    insert(tm, hr + tm.refdep)
    insert(tm, tm.refdep)

    lmaxs,   _ = srclyr(tm, hs + tm.refdep)
    lmaxr,   _ = srclyr(tm, hr + tm.refdep)
    lmaxref, _ = srclyr(tm, tm.refdep)

    elastic = dict(
        SSA=float(tm.TA[lmaxs-1]),  SSC=float(tm.TC[lmaxs-1]),
        SSF=float(tm.TF[lmaxs-1]),  SSL=float(tm.TL[lmaxs-1]),
        SSN=float(tm.TN[lmaxs-1]),  SSR=float(tm.TRho[lmaxs-1]),
        RRA=float(tm.TA[lmaxr-1]),  RRC=float(tm.TC[lmaxr-1]),
        RRF=float(tm.TF[lmaxr-1]),  RRL=float(tm.TL[lmaxr-1]),
        RRN=float(tm.TN[lmaxr-1]),  RRR=float(tm.TRho[lmaxr-1]),
    )

    tfirst, rayp, tstar = fstarr(
        tm, r, lmaxs, lmaxr, lmaxref,
        hs + tm.refdep, hr + tm.refdep,
        ipsvsh, iflsph, dolock)

    return tfirst, elastic, rayp, 0.0, tstar


# ===========================================================================
# Section 15 — estlen   (hprep96.f lines 622-760)
# ===========================================================================

def estlen(tm: TiModel,
           dstmax: float, tmax: float,
           depths_src: List[float], depths_rcv: List[float],
           mname: str, iflsph: int) -> float:
    """
    Estimate Bouchon's wavenumber-integration length L.
    Exact port of Fortran estlen (lines 622-760).

    Bouchon criteria:
      (1)  L > 2 * dstmax
      (2)  first_arrival(L - dstmax) > tmax

    The Fortran iterates with no explicit upper bound;
    we cap at 500 iterations for safety.
    """
    r     = dstmax
    xleng = 2.0 * r

    # Maximum velocity in the model (Fortran lines 726-736)
    vmax = 0.0
    for i in range(tm.mmax):
        trho = float(tm.TRho[i])
        if trho <= 0.0:
            continue
        for mod in [tm.TA[i], tm.TC[i], tm.TF[i]]:
            val = float(mod)
            if val > 0.0:
                v = math.sqrt(val / trho)
                if v > vmax:
                    vmax = v

    xl = tmax * vmax
    if xl > xleng:
        xleng = xl

    nsrc = len(depths_src)
    nrec = len(depths_rcv)

    # Fortran lines 1000-1001: iterate until criterion 2 is met
    for _ in range(500):               # safety cap; Fortran has none
        tfirst_min = 1.0e38
        for hs in depths_src:
            for hr in depths_rcv:
                tp, _, _, _, _ = frstar(tm, xleng - r, hs, hr,
                                        "", 1, iflsph, False)
                if tp < tfirst_min:
                    tfirst_min = tp
        if tfirst_min >= tmax:
            break
        xleng += 0.25 * xleng          # Fortran: xleng = xleng + 0.25*xleng

    # Fortran line 1001 safety floor
    if xleng < 2.0 * r:
        xleng = 2.0 * r

    return xleng


# ===========================================================================
# Section 16 — Fortran FORMAT replication helpers
# ===========================================================================

def _fmt1(a: float, b: float) -> str:
    """format(2e12.4)  — two e-format fields width 12, 4 decimal places."""
    return f"{a:12.4e}{b:12.4e}\n"

def _fmt2(*args: int) -> str:
    """format(3i5)     — up to three integer fields width 5."""
    return "".join(f"{v:5d}" for v in args) + "\n"

def _fmt3(v: int) -> str:
    """format(i5)      — one integer field width 5."""
    return f"{v:5d}\n"

def _fmt4(s: str) -> str:
    """format(a)       — character field."""
    return s + "\n"

def _fmt6(a: float, b: float = 0.0, c: float = 0.0) -> str:
    """format(5x,e14.7,5x,e14.7,5x,e14.7) — three reals."""
    return f"     {a:14.7e}     {b:14.7e}     {c:14.7e}\n"

def _fmt7(cmax: float, c1: float, c2: float, cmin: float) -> str:
    """format(e11.4,5x,e11.4,5x,e11.4,5x,e11.4)."""
    return (f"{cmax:11.4e}     {c1:11.4e}     "
            f"{c2:11.4e}     {cmin:11.4e}\n")


# ===========================================================================
# Section 17 — hprep96 main program
# ===========================================================================

def hprep96(
    mname:    str,
    dfile:    str,
    hs:       float = 0.0,
    hr:       float = 0.0,
    hsfile:   Optional[str] = None,
    hrfile:   Optional[str] = None,
    jbdry:    int   = 10,
    ieqex:    int   = 2,
    cmin:     float = -1.0,
    c1:       float = -1.0,
    c2:       float = -1.0,
    cmax:     float = -1.0,
    xleng:    float = -1.0,
    xfac:     float = 4.0,
    ndec:     int   = 1,
    dstcor:   int   = 0,
    alphat:   float = 2.5,
    flmult:   float = 1.0,
    out_file: str   = "hspec96.dat",
    verbose:  bool  = False,
) -> dict:
    """
    Python equivalent of the Fortran hprep96 main program.

    Reads the earth model, distance file, source/receiver depth files,
    computes/validates all integration parameters, and writes hspec96.dat
    in the format expected by hspec96.

    Returns a dict of all computed quantities.
    """

    # -----------------------------------------------------------------------
    # Load earth model  (Fortran lines 118-124)
    # -----------------------------------------------------------------------
    if not Path(mname).exists():
        raise FileNotFoundError(f"Model file does not exist: {mname}")

    cps_model = _getmod(mname, listmd=verbose)
    if cps_model.ierr < 0:
        raise RuntimeError(f"getmod failed: ierr={cps_model.ierr}")
    iflsph = cps_model.iflsph

    if verbose:
        print(f"Model name: {mname}", flush=True)

    # Build working TiModel (converts iso → TI, calls tdomod)
    tm0 = _build_timodel(cps_model)

    # -----------------------------------------------------------------------
    # Read distance file  (Fortran lines 129-169)
    # -----------------------------------------------------------------------
    if not Path(dfile).exists():
        raise FileNotFoundError(f"Distance file does not exist: {dfile}")

    r_arr:      List[float] = []
    tshift_arr: List[float] = []
    vred_arr:   List[float] = []
    dtmin  = 1.0e30
    n      = 0
    dstmax = 0.0
    dstmin = 1.0e30

    # Fortran: call npow2(ndec)  ← rounds ndec up to power of 2, but ndec
    # is used as a divisor so Fortran intent is just to ensure ndec >= 1.
    # We leave ndec as-is (integer, already set by user).

    with open(dfile) as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                parts = raw.split()
                rr   = float(parts[0])
                dt_i = float(parts[1])
                nn   = int(float(parts[2]))
                tt   = float(parts[3])
                vr   = float(parts[4])
            except (ValueError, IndexError):
                break           # mirrors Fortran end=/err= branch

            # Fortran lines 154-157
            if ndec > 1:
                nn   = nn // ndec
                dt_i = dt_i * ndec

            # Fortran line 158
            nn = npow2(nn)

            if nn > n:      n      = nn
            if dt_i < dtmin and dt_i > 0.0:  dtmin = dt_i
            if rr > dstmax: dstmax = rr
            if rr < dstmin: dstmin = rr

            r_arr.append(abs(rr))
            tshift_arr.append(tt)
            vred_arr.append(vr)

    if not r_arr:
        raise ValueError("No valid entries in distance file")

    ndist = len(r_arr)
    dt    = dtmin
    delt  = dt
    n1    = 1
    n2    = n // 2 + 1

    # -----------------------------------------------------------------------
    # Source depths  (Fortran lines 173-198)
    # Also insert each depth into the working model.
    # -----------------------------------------------------------------------
    # We keep a private tm for insert() calls; tm0 stays clean for frstar.
    tm_work = copy.deepcopy(tm0)

    src_depths: List[float] = []
    if not hsfile or hsfile.strip() == "":
        # single depth from -HS command-line option
        src_depths.append(float(hs))
        insert(tm_work, float(hs) + tm_work.refdep)
    else:
        if not Path(hsfile).exists():
            raise FileNotFoundError(f"Source depth file does not exist: {hsfile}")
        with open(hsfile) as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    hsi = float(raw.split()[0])
                except (ValueError, IndexError):
                    break
                src_depths.append(hsi)
                insert(tm_work, hsi + tm_work.refdep)

    # -----------------------------------------------------------------------
    # Receiver depths  (Fortran lines 200-227)
    # -----------------------------------------------------------------------
    rcv_depths: List[float] = []
    if not hrfile or hrfile.strip() == "":
        rcv_depths.append(float(hr))
        insert(tm_work, float(hr) + tm_work.refdep)
    else:
        if not Path(hrfile).exists():
            raise FileNotFoundError(f"Receiver depth file does not exist: {hrfile}")
        with open(hrfile) as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    hri = float(raw.split()[0])
                except (ValueError, IndexError):
                    break
                rcv_depths.append(hri)
                insert(tm_work, hri + tm_work.refdep)

    nsrc = len(src_depths)
    nrec = len(rcv_depths)

    # -----------------------------------------------------------------------
    # Estimate xleng if not provided  (Fortran lines 233-260)
    # -----------------------------------------------------------------------
    if xleng <= 0.0:
        # Compute tmax and zmax  (Fortran lines 239-257)
        tmax = 0.0
        zmax = 0.0
        for hsi in src_depths:
            for hri in rcv_depths:
                dz = abs(hsi - hri)
                if dz > zmax:
                    zmax = dz
                for k in range(ndist):
                    t0 = gett0(r_arr[k], hsi, hri,
                                tshift_arr[k], vred_arr[k], dstcor)
                    tm = t0 + (n - 1) * delt
                    if tm > tmax:
                        tmax = tm

        # Fortran lines 258-259: call estlen(...)
        xleng = estlen(tm_work, dstmax, tmax,
                       src_depths, rcv_depths, mname, iflsph)
        if verbose:
            print(f"Estimated xleng = {xleng:.4f} km")

    # -----------------------------------------------------------------------
    # Phase-velocity filter check  (Fortran line 303)
    # -----------------------------------------------------------------------
    cmax, c1, c2, cmin = chkwvl(cmax, c1, c2, cmin)

    # -----------------------------------------------------------------------
    # Write hspec96.dat  (Fortran lines 264-311)
    # Format statements are reproduced exactly.
    # -----------------------------------------------------------------------
    with open(out_file, "w") as fh:
        # format(3i5): dstcor, 0, 0   → Fortran: write(2,2)dstcor
        fh.write(_fmt2(dstcor, 0, 0))
        # format(2e12.4): alphat, delt
        fh.write(_fmt1(alphat, delt))
        # format(3i5): n, n1, n2
        fh.write(_fmt2(n, n1, n2))
        # format(i5): ieqex
        fh.write(_fmt3(ieqex))
        # format(i5): jbdry
        fh.write(_fmt3(jbdry))
        # format(a): mname  (trimmed, matching lgstr)
        fh.write(_fmt4(mname.rstrip()))
        # format(2e12.4): xleng*flmult, xfac
        fh.write(_fmt1(xleng * flmult, xfac))
        # source depths: count then each depth
        fh.write(_fmt3(nsrc))
        for hsi in src_depths:
            fh.write(_fmt6(hsi))
        # receiver depths
        fh.write(_fmt3(nrec))
        for hri in rcv_depths:
            fh.write(_fmt6(hri))
        # distances
        fh.write(_fmt3(ndist))
        for k in range(ndist):
            fh.write(_fmt6(r_arr[k], tshift_arr[k], vred_arr[k]))
        # phase-velocity filter  format(e11.4,5x,...)
        fh.write(_fmt7(cmax, c1, c2, cmin))

    if verbose:
        print(f"Written: {out_file}")

    return dict(
        mname=mname, dfile=dfile, iflsph=iflsph,
        alphat=alphat, dt=delt, n=n, n1=n1, n2=n2,
        ieqex=ieqex, jbdry=jbdry,
        xleng=xleng, flmult=flmult, xfac=xfac,
        src_depths=src_depths, rcv_depths=rcv_depths,
        r=r_arr, tshift=tshift_arr, vred=vred_arr,
        cmax=cmax, c1=c1, c2=c2, cmin=cmin,
        dstcor=dstcor, ndist=ndist, nsrc=nsrc, nrec=nrec,
        tm=tm_work,
    )

