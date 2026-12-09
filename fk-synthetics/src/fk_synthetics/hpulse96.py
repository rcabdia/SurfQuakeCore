"""
hpulse96.py
===========
Python re-implementation of the Fortran-77 program HPULSE96
(Computer Programs in Seismology, R. B. Herrmann, Saint Louis University).

I/O
---
Binary reading is fully delegated to the caller-supplied ``read_hspec96_grn``
function.  Pass its return value to :meth:`HPulse96.run`.  This module
contains only the DSP core (pulse generation, FFT, convolution) and the
ObsPy / MiniSEED output layer.

Expected dict layout returned by ``read_hspec96_grn``
------------------------------------------------------
{
    "iprog": int,
    "alpha": float,        # damping coefficient used by hspec96
    "fl":    float,        # low-frequency corner
    "fu":    float,        # high-frequency corner (hard filter)
    "dt":    float,        # sample interval [s]
    "n":     int,          # number of time samples (power of 2)
    "n1":    int,          # first non-zero frequency index (1-based)
    "n2":    int,          # last  non-zero frequency index (1-based)
    "df":    float,        # frequency spacing [Hz]
    "nyq2":  int,
    "mname": str,          # model name
    "blocks": [            # one entry per (distance, depth) pair
        {
            "dist_km": float,
            "t0":      float,   # reduced travel-time offset [s]
            "hs_km":   float,   # source depth [km]
            "hr_km":   float,   # receiver depth [km]
            "tp":      float,   "tsv": float,  "tsh": float,
            "ti":      {"SA": float, "SC": float, "SF": float,
                        "SL": float, "SN": float, "SR": float},
            "ksrc":    np.ndarray shape (21,) int32,
            "spec":    np.ndarray shape (21, nyq) complex64,
                       # spec[jk, fi] = GF component jk at 0-based freq index fi
        },
        ...
    ],
}

Faithfully reproduces
---------------------
* All five source-time functions (triangular, parabolic, Ohnaka, Dirac, user)
* The hand-rolled Cooley-Tukey FFT (zfour) with the identical incremental
  sin/cos recurrence and dt/df physical scaling
* float32 / complex64 arithmetic throughout  (Fortran REAL*4 / COMPLEX)
* Damping-factor loops, frequency-domain differentiation/integration,
  Hermitian symmetry restoration and inverse transform
* Zero-phase shift option (-Z) and step/impulse source modes (-STEP / -IMP)
* All 21 GF components with correct orientation codes

Dependencies
------------
    numpy, obspy

Usage
-----
    from your_reader import read_hspec96_grn
    from hpulse96 import HPulse96

    grn = read_hspec96_grn("hspec96.grn")
    # f77 original CPS
    # hpulse96 -p -l 1 -V -STEP # f77 original CPS
    st = HPulse96(pulse_type="parabolic", ntau=1, idva=1, dostep=True).run(grn)

    # hpulse96 -t -l 2 -D -IMP
    st = HPulse96(pulse_type="triangular", ntau=2, idva=0, dostep=False).run(grn)

Mapping
------
#st.plot()
| Fortran flag | Meaning (Fortran help)   | Python `HPulse96(...)`             |
| ------------ | ------------------------ | ---------------------------------- |
| `-t`         | Triangular pulse         | `pulse_type="triangular"`          |
| `-p`         | Parabolic pulse          | `pulse_type="parabolic"`           |
| `-o`         | Ohnaka pulse             | `pulse_type="ohnaka"`              |
| `-i`         | Dirac delta              | `pulse_type="dirac"`               |
| `-F rfile`   | User supplied pulse file | `pulse_type="user", rfile="rfile"` |

| Fortran flag | Meaning                      | Python                                                 |
| ------------ | ---------------------------- | ------------------------------------------------------ |
| `-l L`       | duration control (default 1) | `ntau=L`                                               |
| `-a alpha`   | Ohnaka shape parameter       | `alpha=alpha` *(only used when `pulse_type="ohnaka"`)* |

| Fortran flag | Meaning                       | Python   |
| ------------ | ----------------------------- | -------- |
| `-D`         | displacement                  | `idva=0` |
| `-V`         | velocity (default in Fortran) | `idva=1` |
| `-A`         | acceleration                  | `idva=2` |

| Fortran flag | Meaning                               | Python         |
| ------------ | ------------------------------------- | -------------- |
| `-STEP`      | step-like integral of pulse (default) | `dostep=True`  |
| `-IMP`       | impulse-like pulse with unit area     | `dostep=False` |

| Fortran flag | Meaning                         | Python         |
| ------------ | ------------------------------- | -------------- |
| `-m mult`    | amplitude multiplier            | `xmult=mult`   |
| `-Z`         | zero-phase triangular/parabolic | `dozero=True`  |
| *(no flag)*  | normal phase                    | `dozero=False` |
| `-h`, `-?`   | help                            | *(CLI only)*   |

ZDD Vertical Component 45° dip slip
RDD Radial Component 45° dip slip
ZDS Vertical Component 90° dip slip
RDS Radial Component 90° dip slip
TDS Tangential Component 90° dip slip
ZSS Vertical Component vertical strike slip
RSS Radial Component vertical strike slip
TSS Tangential Component vertical strike slip
ZEX Vertical Component Explosion
REX Radial Component Explosion
RVF Vertical Component Downward Vertical Force
ZHF Vertical Component Horizontal Force
RHF Radial Component Horizontal Force
THF Tangential Component Horizontal Force
PEX Pressure in Fluid for Explosion
PDD Pressure in Fluid for DD source in solid
PDS Pressure in Fluid for DS source in solid
PSS Pressure in Fluid for SS source in solid
PVF Pressure in Fluid for VF source in solid
PHF Pressure in Fluid for HF source in solid
"""

from __future__ import annotations

import re
import struct
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
import numpy as np
from obspy import UTCDateTime, Stream, Trace
from obspy.core import Stats
# ---------------------------------------------------------------------------
# Constants matching the Fortran PARAMETER statements
# ---------------------------------------------------------------------------
NSAMP: int = 16384   # parameter (NSAMP=16384)
NFREQ: int = 8193    # parameter (NFREQ=8193)  = NSAMP/2 + 1

# 21 Green's function component names (0-indexed here, 1-indexed in Fortran)
# data ost/'ZDD','RDD','ZDS','RDS','TDS','ZSS','RSS','TSS','ZEX','REX',
#          'ZVF','RVF','ZHF','RHF','THF','PEX','PDD','PDS','PSS','PVF','PHF'/
OST: list[str] = [
    "ZDD", "RDD",
    "ZDS", "RDS", "TDS",
    "ZSS", "RSS", "TSS",
    "ZEX", "REX",
    "ZVF", "RVF",
    "ZHF", "RHF", "THF",
    "PEX", "PDD", "PDS", "PSS", "PVF", "PHF",
]

# Orientation flag: 1=vertical, 4=radial, 5=transverse
# data iszrt/1,4, 1,4,5, 1,4,5, 1,4, 1,4, 1,4,5, 1,1,1,1,1,1/
ISZRT: list[int] = [
    1, 4,
    1, 4, 5,
    1, 4, 5,
    1, 4,
    1, 4,
    1, 4, 5,
    1, 1, 1, 1, 1, 1,
]

_CMPINC: dict[int, float] = {1: -90.0, 4: 0.0, 5:  0.0}
_CMPAZ:  dict[int, float] = {1:   0.0, 4: 0.0, 5: 90.0}

class FortranUnformattedReader:
    """Reader for gfortran-style sequential unformatted files (4-byte record markers)."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.fh = open(self.path, "rb")

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def read_record(self) -> bytes:
        head = self.fh.read(4)
        if not head:
            raise EOFError("EOF while reading record marker")
        (nbytes,) = struct.unpack("<i", head)
        payload = self.fh.read(nbytes)
        tail = self.fh.read(4)
        if len(payload) != nbytes or len(tail) != 4:
            raise EOFError("Truncated Fortran record")
        (nbytes2,) = struct.unpack("<i", tail)
        if nbytes2 != nbytes:
            raise IOError(f"Record length mismatch: {nbytes} != {nbytes2}")
        return payload

def read_hspec96_grn(path: Union[str, Path]) -> Dict[str, Any]:
    """Read CPS hspec96.grn (gfortran unformatted) into Python structures.

    Header record layout (CPS):
      alpha, fl, fu, delt, n, n1, n2, df, nyq2

    Mixed types in a single record:
      4 REAL*4 + 3 INT*4 + 1 REAL*4 + 1 INT*4 = 36 bytes
    """
    p = Path(path)

    with FortranUnformattedReader(p) as r:
        iprog_rec = r.read_record()
        if len(iprog_rec) != 4:
            raise ValueError(f"Unexpected iprog record length {len(iprog_rec)}")
        iprog = struct.unpack("<i", iprog_rec)[0]

        rec = r.read_record()
        if len(rec) != 36:
            raise ValueError(
                f"Unexpected header record length {len(rec)} (expected 36). "
                "File may be non-gfortran, different CPS build, or use 8-byte markers."
            )

        alpha, fl, fu, delt = struct.unpack("<4f", rec[:16])
        n, n1, n2 = struct.unpack("<3i", rec[16:28])
        df = struct.unpack("<f", rec[28:32])[0]
        nyq2 = struct.unpack("<i", rec[32:36])[0]

        mname_bytes = r.read_record()
        mname = mname_bytes.decode("ascii", errors="ignore").rstrip(" \x00")

        n = int(n)
        n1 = int(n1)
        n2 = int(n2)
        if n <= 0:
            raise ValueError(f"Parsed n={n} from file; header parse likely wrong.")

        nyq = n // 2 + 1
        if not (1 <= n1 <= n2 <= nyq):
            raise ValueError(f"Parsed (n1,n2)=({n1},{n2}) inconsistent with n={n} (nyq={nyq}).")

        blocks: List[Dict[str, Any]] = []

        while True:
            payload = r.read_record()

            if len(payload) == 8:
                rr, tt0 = struct.unpack("<2f", payload)
                if rr < 0:
                    break
                raise ValueError("Unexpected 2-float record that is not sentinel")

            if len(payload) != 52:
                raise ValueError(f"Unexpected block header record length {len(payload)} (expected 52).")

            (dist_km, t0, hs_km, hr_km, tp, tsv, tsh, sa, sc, sf, sl, sn, sr) = struct.unpack("<13f", payload)

            ksrc_payload = r.read_record()
            if len(ksrc_payload) != 84:
                raise ValueError(f"Unexpected ksrc record length {len(ksrc_payload)} (expected 84).")
            ksrc = np.frombuffer(ksrc_payload, dtype="<i4", count=21).copy()
            jj_idx = np.nonzero(ksrc != 0)[0]

            spec = np.zeros((21, nyq), dtype=np.complex64)

            for ii in range(n1, n2 + 1):
                fi = ii - 1
                for jj in jj_idx:
                    rec2 = r.read_record()
                    if len(rec2) != 8:
                        raise ValueError("Unexpected data record length (expected 8 bytes for 2 float32).")
                    datar, datai = struct.unpack("<2f", rec2)
                    spec[jj, fi] = np.complex64(datar + 1j * datai)

            blocks.append(
                dict(
                    dist_km=float(dist_km),
                    t0=float(t0),
                    hs_km=float(hs_km),
                    hr_km=float(hr_km),
                    tp=float(tp),
                    tsv=float(tsv),
                    tsh=float(tsh),
                    ti=dict(SA=float(sa), SC=float(sc), SF=float(sf), SL=float(sl), SN=float(sn), SR=float(sr)),
                    ksrc=ksrc,
                    spec=spec,
                )
            )

    return dict(
        iprog=int(iprog),
        alpha=float(alpha),
        fl=float(fl),
        fu=float(fu),
        dt=float(delt),
        n=int(n),
        n1=int(n1),
        n2=int(n2),
        df=float(df),
        nyq2=int(nyq2),
        mname=mname,
        blocks=blocks,
    )

# ---------------------------------------------------------------------------
# FFT — exact port of the Fortran ``zfour`` subroutine
# ---------------------------------------------------------------------------

def _zfour(zarr: np.ndarray, isign: int,
           dt: np.float32, df: np.float32) -> None:
    """
    In-place Cooley-Tukey FFT — direct port of the Fortran ``zfour``
    (lines 710-841 of hpulse96.f).

    Parameters
    ----------
    zarr  : complex64 ndarray of length nn (power of two), modified in-place
    isign : -1 → time→freq (forward),  +1 → freq→time (inverse)
    dt    : sample interval  [float32]
    df    : frequency spacing [float32]

    Uses the incremental trig recurrence (no sin/cos inside butterfly loop)
    and dt/df physical scaling, matching the Fortran float32 trajectory.
    """
    nn: int = len(zarr)

    # ---- bit-reversal permutation (Fortran lines 762-784) -----------------
    jj = 1
    for ii in range(1, nn + 1):
        if ii < jj:
            zarr[jj - 1], zarr[ii - 1] = zarr[ii - 1], zarr[jj - 1]
        mm = nn >> 1
        while True:
            if jj <= mm:
                break
            jj -= mm
            mm >>= 1
            if mm < 1:
                break
        jj += mm

    # ---- butterfly loop (Fortran lines 785-816) ---------------------------
    mmax = 1
    while mmax < nn:
        istep  = 2 * mmax
        theta  = np.float32(6.283185307) / np.float32(isign * 2 * mmax)
        sinth  = np.float32(np.sin(float(theta) / 2.0))
        wstpr  = np.float32(-2.0) * sinth * sinth
        wstpi  = np.float32(np.sin(float(theta)))
        wr     = np.float32(1.0)
        wi     = np.float32(0.0)
        for mm in range(1, mmax + 1):
            for ii in range(mm, nn + 1, istep):
                jj    = ii + mmax
                ztemp = np.complex64(complex(wr, wi)) * zarr[jj - 1]
                zarr[jj - 1] = zarr[ii - 1] - ztemp
                zarr[ii - 1] = zarr[ii - 1] + ztemp
            # incremental sin/cos recurrence (no trig call)
            tempr = wr
            wr    = wr * wstpr - wi * wstpi + wr
            wi    = wi * wstpr + tempr * wstpi + wi
        mmax = istep

    # ---- physical scaling (Fortran lines 825-839) -------------------------
    scale = np.float32(dt) if isign < 0 else np.float32(df)
    for i in range(nn):
        zarr[i] = zarr[i] * scale


def _zfour_fast(zarr: np.ndarray, isign: int,
                dt: np.float32, df: np.float32) -> None:
    """
    NumPy-accelerated equivalent of ``_zfour``.

    Preserves float32 domain and the same dt/df physical scaling.
    Difference vs. the exact recurrence is at the float32 rounding level
    (~1e-7 relative).  Use HPulse96(use_fast_fft=False) for exact match.
    """
    nn = len(zarr)
    if isign == -1:
        tmp    = np.fft.fft(zarr.astype(np.complex128)).astype(np.complex64)
        zarr[:] = tmp * np.float32(dt)
    else:
        tmp    = np.fft.ifft(zarr.astype(np.complex128)).astype(np.complex64)
        zarr[:] = tmp * np.float32(nn) * np.float32(df)


# ---------------------------------------------------------------------------
# Source-time-function generators
# ---------------------------------------------------------------------------

def _pulpd(tau: np.float32, dt: np.float32, nt: int) -> tuple[np.ndarray, int]:
    """
    Parabolic pulse — far-field displacement, unit area.
    Port of Fortran ``pulpd`` (lines 843-888).
    """
    x     = np.zeros(NSAMP, dtype=np.float32)
    ltest = 0
    l     = nt
    TL    = tau
    t1    = np.float32(0.01) * dt
    t2    = t1 + tau
    t3    = t2 + tau
    t4    = t3 + tau
    t5    = t4 + tau

    for i in range(1, nt + 1):
        t  = np.float32(i - 1) * dt
        z  = t - t1
        xi = np.float32(0.0)
        if   t >= t1 and t < t2:
            xi =  np.float32( 0.5) * (z / TL) ** 2
        elif t >= t2 and t < t3:
            xi =  np.float32(-0.5) * (z / TL) ** 2 + np.float32(2.0) * (z / TL) - np.float32(1.0)
        elif t >= t3 and t < t4:
            xi =  np.float32(-0.5) * (z / TL) ** 2 + np.float32(2.0) * (z / TL) - np.float32(1.0)
        elif t >= t4 and t < t5:
            xi =  np.float32( 0.5) * (z / TL) ** 2 - np.float32(4.0) * (z / TL) + np.float32(8.0)
        elif t >= t5:
            ltest += 1
            if ltest == 1:
                l = i
        x[i - 1] = xi

    norm = np.float32(2.0) * TL
    for i in range(nt):
        x[i] = x[i] / norm

    return x, l


def _pulod(alp: np.float32, dt: np.float32, nt: int) -> tuple[np.ndarray, int]:
    """
    Ohnaka slip-history pulse.
    Port of Fortran ``pulod`` (lines 890-919).
    """
    x     = np.zeros(NSAMP, dtype=np.float32)
    ltest = 0
    l     = nt
    al2   = alp * alp

    for i in range(1, nt + 1):
        t   = np.float32(i - 1) * dt
        arg = alp * t
        if arg <= np.float32(25.0):
            x[i - 1] = al2 * t * np.float32(np.exp(-float(arg)))
        else:
            ltest += 1
            if ltest == 1:
                l = i

    return x, l


def _pultd(tau: np.float32, dt: np.float32, nt: int) -> tuple[np.ndarray, int]:
    """
    Triangular pulse — far-field displacement, unit area.
    Port of Fortran ``pultd`` (lines 921-969).
    """
    x     = np.zeros(NSAMP, dtype=np.float32)
    ltest = 0
    l     = nt
    dt1   = tau
    dt2   = np.float32(0.0)
    dt3   = tau
    t1    = dt1
    t2    = t1 + dt2
    t3    = t2 + dt3
    fac   = np.float32(1.0) / (np.float32(0.5) * dt1 + dt2 + np.float32(0.5) * dt3)
    v3    = -fac / dt3

    for i in range(1, nt + 1):
        t = np.float32(i - 1) * dt
        if t <= t1:
            x[i - 1] = t * fac / dt1
        elif t <= t2:
            x[i - 1] = fac
        elif t <= t3:
            x[i - 1] = fac + v3 * (t - t2)
        else:
            x[i - 1] = np.float32(0.0)
            ltest += 1
            if ltest == 1:
                l = i

    return x, l


def _puldd(dt: np.float32, n: int) -> tuple[np.ndarray, int]:
    """
    Dirac delta function.
    Port of Fortran ``puldd`` (lines 971-992).
    """
    x    = np.zeros(NSAMP, dtype=np.float32)
    x[0] = np.float32(1.0) / dt
    return x, 1


def _area(y: np.ndarray, dx: float) -> float:
    """Trapezoidal area (np.trapz / np.trapezoid differ across NumPy versions)."""
    if y.size == 1:
        return float(y[0]) * dx
    return float(dx * (y.sum() - 0.5 * (y[0] + y[-1])))


def _pulud(rfile: str, n: int, dt: Optional[np.float32] = None
           ) -> tuple[np.ndarray, int, np.float32, np.float32]:
    """
    User-defined pulse from ASCII file.
    Port of Fortran ``pulud`` (lines 994-1019).

    File format (free format, whitespace separated):
        line 1:  np  dtt
        line 2+: x(1) x(2) ... x(np)      (any number of values per line)

    If ``dt`` is given and differs from ``dtt``, the pulse is resampled to
    ``dt`` by linear interpolation (keeping its area), so it can be
    convolved with Green's functions of that sampling.

    Returns (x, l, tau, dtt) with dtt the sampling of the returned pulse.
    """
    path = Path(rfile)
    if not path.is_file():
        raise FileNotFoundError(f"User pulse file not found: {rfile}")
    tokens = path.read_text().split()
    try:
        np_pts = int(float(tokens[0]))
        dtt = np.float32(tokens[1])
        vals = np.array(tokens[2:2 + np_pts], dtype=np.float32)
    except (IndexError, ValueError) as e:
        raise ValueError(
            f"User pulse file {rfile}: first line must be 'npts dt', followed "
            f"by npts sample values ({e})") from None
    if np_pts < 1 or dtt <= 0:
        raise ValueError(f"User pulse file {rfile}: need npts >= 1 and dt > 0")
    if vals.size < np_pts:
        raise ValueError(f"User pulse file {rfile}: header says {np_pts} samples, "
                         f"found {vals.size}")

    if dt is not None and not np.isclose(dtt, dt, rtol=1e-5):
        t_in = np.arange(np_pts, dtype=np.float64) * float(dtt)
        n_out = int(np.floor(t_in[-1] / float(dt))) + 1
        t_out = np.arange(n_out, dtype=np.float64) * float(dt)
        res = np.interp(t_out, t_in, vals.astype(np.float64))
        area_in = _area(vals.astype(np.float64), float(dtt))
        area_out = _area(res, float(dt))
        if area_out != 0.0:
            res *= area_in / area_out
        warnings.warn(f"User pulse dt={float(dtt):g} s resampled to the Green's "
                      f"function dt={float(dt):g} s ({np_pts} -> {n_out} samples).",
                      stacklevel=4)
        vals, np_pts, dtt = res.astype(np.float32), n_out, np.float32(dt)

    if np_pts > NSAMP:
        raise ValueError(f"User pulse has {np_pts} samples, maximum is {NSAMP}")
    x = np.zeros(NSAMP, dtype=np.float32)
    x[:np_pts] = vals[:np_pts]
    tau = np.float32(np_pts - 1) * dtt
    return x, np_pts, tau, dtt


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class HPulse96:
    """
    Python equivalent of Fortran HPULSE96.

    Binary I/O is fully handled by the caller's ``read_hspec96_grn``.
    Pass its return dict to :meth:`run`.

    Parameters
    ----------
    pulse_type : str
        ``"triangular"`` (-t), ``"parabolic"`` (-p), ``"ohnaka"`` (-o),
        ``"dirac"`` (-i), ``"user"`` (-F).
    ntau : int
        Pulse-duration factor (-l L, default 1).
    alpha : float
        Ohnaka shape parameter (-a, default 1.0).
    idva : int
        Output: 0=displacement (-D), 1=velocity (-V, default), 2=accel (-A).
    xmult : float
        Amplitude multiplier (-m, default 1.0).
    rfile : str or None
        Path to user-supplied pulse file (-F).
    dozero : bool
        Zero-phase shift for triangular/parabolic pulse (-Z).
    dostep : bool
        ``True``  → step-like source  (-STEP, default).
        ``False`` → impulsive source  (-IMP).
    use_fast_fft : bool
        ``True`` (default) — NumPy FFT, float32-scaled, ~1e-7 rel. diff.
        ``False``           — exact Fortran trig-recurrence butterfly.
    network : str
        SEED network code (default ``"SY"``).
    station : str
        SEED station code (default ``"GRN21"``).
    """

    def __init__(
        self,
        pulse_type:   str           = "triangular",
        ntau:         int           = 1,
        alpha:        float         = 1.0,
        idva:         int           = 1,
        xmult:        float         = 1.0,
        rfile:        Optional[str] = None,
        dozero:       bool          = False,
        dostep:       bool          = True,
        use_fast_fft: bool          = True,
        network:      str           = "SY",
        station:      str           = "GRN21",
        outputdir:    Optional[str] = None

    ) -> None:
        valid = {"triangular", "parabolic", "ohnaka", "dirac", "user"}
        if pulse_type not in valid:
            raise ValueError(f"pulse_type must be one of {valid}")
        if pulse_type == "user" and rfile is None:
            raise ValueError("rfile must be provided when pulse_type='user'")

        self.pulse_type   = pulse_type
        self.ntau         = int(ntau)
        self.alpha        = np.float32(alpha)
        self.idva         = int(idva)
        self.xmult        = np.float32(xmult)
        self.rfile        = rfile
        self.dozero       = bool(dozero)
        self.dostep       = bool(dostep)
        self.use_fast_fft = use_fast_fft
        self.network      = network
        self.station      = station
        self.outputdir    = outputdir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, grn: Dict[str, Any]) -> Stream:
        """
        Execute the full hpulse96 workflow.

        Parameters
        ----------
        grn : dict
            Return value of your ``read_hspec96_grn`` function.

        Returns
        -------
        obspy.Stream
            One Trace per present GF component per (distance, depth) block.
        """
        # ---- unpack global header ----------------------------------------
        alpha = np.float32(grn["alpha"])
        fu    = np.float32(grn["fu"])
        dt    = np.float32(grn["dt"])
        n     = int(grn["n"])
        n1    = int(grn["n1"])
        n2    = int(grn["n2"])
        df    = np.float32(grn["df"])
        mname = grn["mname"]

        # Fortran lines 756-758: dt/df consistency guard
        if dt == 0.0:
            dt = np.float32(1.0 / (n * float(df)))
        if df == 0.0:
            df = np.float32(1.0 / (n * float(dt)))
        if dt != np.float32(n * float(df)):
            df = np.float32(1.0 / (n * float(dt)))

        nyq = n // 2 + 1

        # ---- build source-time function ----------------------------------
        tau, x, duration = self._build_pulse(dt, n)

        if not self.dozero:
            duration = np.float32(0.0)

        # ---- damped forward FFT of pulse (Fortran lines 296-312) ---------
        # zdata(i) = cmplx(fac * x(i) * xmult, 0);  fac *= exp(-alpha*dt)
        fac   = np.float32(1.0)
        dfac  = np.float32(np.exp(-float(alpha) * float(dt)))
        zdata = np.zeros(NSAMP, dtype=np.complex64)

        for i in range(n):
            zdata[i] = np.complex64(fac * x[i] * self.xmult)
            fac = fac * dfac

        self._fft(zdata, n, -1, dt, df)

        # Zero out frequencies outside the band (Fortran lines 304-309)
        for i in range(1, nyq + 1):
            freq = np.float32(i - 1) * df
            if freq > fu or i < n1 or i > n2:
                zdata[i - 1] = np.complex64(0.0)

        # datas[:nyq] = pulse spectrum, reused for every block
        datas = zdata[:nyq].copy()

        # ---- loop over (distance, depth) blocks --------------------------
        st = Stream()
        for blk in grn["blocks"]:
            st += self._process_block(
                blk, datas, alpha, dt, df, n, n1, n2, nyq, duration, mname,
            )
        return st

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fft(self, zarr: np.ndarray, n: int,
             isign: int, dt: np.float32, df: np.float32) -> None:
        """In-place FFT on zarr[:n], dispatching to exact or fast variant."""
        view = zarr[:n]
        if self.use_fast_fft:
            _zfour_fast(view, isign, dt, df)
        else:
            _zfour(view, isign, dt, df)

    def _build_pulse(
        self, dt: np.float32, n: int,
    ) -> tuple[np.ndarray, np.float32, np.float32]:
        """
        Generate the source-time function.

        Returns
        -------
        tau      : float32 — characteristic duration
        x        : float32 array of length NSAMP (only first n samples used)
        duration : float32 — half-width for zero-phase shift correction
        """
        ntau     = self.ntau
        duration = np.float32(0.0)
        tau      = dt if ntau <= 0 else np.float32(ntau) * dt  # lines 244-248

        if self.pulse_type == "triangular":
            x, _     = _pultd(tau, dt, n)
            duration = np.float32(2.0 * ntau) * dt

        elif self.pulse_type == "parabolic":
            x, _     = _pulpd(tau, dt, n)
            duration = np.float32(4.0 * ntau) * dt

        elif self.pulse_type == "ohnaka":
            alp  = self.alpha if self.alpha > 0.0 else np.float32(1.0)
            x, _ = _pulod(alp, dt, n)

        elif self.pulse_type == "dirac":
            x, _ = _puldd(dt, n)

        else:  # "user"
            x, _, tau, _ = _pulud(self.rfile, n, dt)
            duration = tau  # lines 287-288

        return tau, x, duration

    def _process_block(
        self,
        blk:      Dict[str, Any],
        datas:    np.ndarray,       # complex64 (nyq,) — pulse spectrum
        alpha:    np.float32,
        dt:       np.float32,
        df:       np.float32,
        n:        int,
        n1:       int,
        n2:       int,
        nyq:      int,
        duration: np.float32,
        mname:    str,
    ) -> Stream:
        """
        Process one (distance, depth) block and return a Stream.

        Mirrors Fortran lines 1300-1493 (the jk loop).

        The reader has already demultiplexed the raw data into
        ``blk["spec"][jk, fi]``  (component 0-based jk, 0-based freq index fi),
        so no scratch-file emulation is needed here.
        """
        dist_km = float(blk["dist_km"])
        t0      = float(blk["t0"])
        hs_km   = float(blk["hs_km"])
        hr_km   = float(blk["hr_km"])
        tp      = float(blk["tp"])
        tsv     = float(blk["tsv"])
        tsh     = float(blk["tsh"])
        ti      = blk["ti"]          # {"SA":…, "SC":…, …}
        ksrc    = blk["ksrc"]        # (21,) int32  — 0 means component absent
        spec    = blk["spec"]        # (21, nyq) complex64

        st    = Stream()
        zdata = np.zeros(NSAMP, dtype=np.complex64)

        for jk in range(21):
            if ksrc[jk] == 0:
                continue

            # Zero the working array (Fortran lines 1393-1395)
            zdata[:] = np.complex64(0.0)

            # ---- multiply GF spectrum by pulse spectrum and
            #      apply integration / differentiation (lines 1397-1447) ----
            for i in range(n1, n2 + 1):
                fi     = i - 1                  # 0-based freq index
                prod   = spec[jk, fi] * datas[fi]

                # omega = 2π (i-1) df    (Fortran line 401)
                omega  = np.float32(6.2831853) * np.float32(i - 1) * df
                # s = (alpha + i*omega) in the Laplace / damped-frequency sense
                s      = np.complex64(complex(float(alpha), float(omega)))

                if jk < 15:
                    # Displacement / velocity / acceleration GFs (jk 0..14)
                    if self.dostep:
                        # Step-like source (default):
                        # GFs are inherently velocity; integrate / diff as needed
                        if self.idva == 0:
                            prod = prod / s        # → displacement
                        elif self.idva == 2:
                            prod = prod * s        # → acceleration
                        # idva == 1 (velocity): no change
                    else:
                        # Impulsive source:
                        if self.idva == 1:
                            prod = prod * s        # → velocity
                        elif self.idva == 2:
                            prod = prod * s * s    # → acceleration
                        # idva == 0 (displacement): no change

                else:
                    # Pressure-field components (jk 15..20, Fortran jk >= 16)
                    if self.dostep:
                        prod = -prod * s
                    else:
                        prod = -prod * s * s

                zdata[fi] = prod

            # ---- Hermitian symmetry (Fortran lines 444-446) ---------------
            # zdata(n+2-i) = conjg(zdata(i))   for i != 1
            for i in range(n1, n2 + 1):
                if i != 1:
                    zdata[n + 2 - i - 1] = np.conj(zdata[i - 1])

            # Force Nyquist bin to real (Fortran line 448)
            zdata[nyq - 1] = np.complex64(complex(zdata[nyq - 1].real, 0.0))

            # ---- inverse FFT (Fortran line 449) ---------------------------
            self._fft(zdata, n, +1, dt, df)

            # ---- undo damping (Fortran lines 453-458) ---------------------
            # fac = exp(alpha*t0); multiply by exp(alpha*dt) each sample step
            fac   = np.float32(np.exp(float(alpha) * t0))
            dfac  = np.float32(np.exp(float(alpha) * float(dt)))
            x_out = np.empty(n, dtype=np.float32)
            for i in range(n):
                x_out[i] = np.float32((zdata[i] * fac).real)
                fac = fac * dfac

            st += self._make_trace(
                data    = x_out,
                dt      = float(dt),
                t0      = t0,
                duration= float(duration),
                jk      = jk,
                dist_km = dist_km,
                hs_km   = hs_km,
                hr_km   = hr_km,
                tp=tp, tsv=tsv, tsh=tsh,
                ti      = ti,
                mname   = mname,
            )

        if self.outputdir:
            self.write_traces_h5(st, self.outputdir)

        return st

    def _make_trace(
        self,
        data:     np.ndarray,
        dt:       float,
        t0:       float,
        duration: float,
        jk:       int,
        dist_km:  float,
        hs_km:    float,
        hr_km:    float,
        tp: float, tsv: float, tsh: float,
        ti:       Dict[str, float],
        mname:    str,
    ) -> Trace:
        """
        Wrap a time-series in an ObsPy Trace with SEED-compatible headers.

        Channel is set to the 3-char GF name (e.g. ``ZDD``, ``RDS``).
        All seismological metadata is stored in ``stats["hpulse96"]`` so
        nothing is silently lost when writing MiniSEED.
        """
        comp_name = OST[jk]
        iszrt_val = ISZRT[jk]

        # ssec = t0 - 0.5 * duration  (Fortran line 487)
        starttime = UTCDateTime(0.0) + (t0 - 0.5 * duration)

        stats           = Stats()
        stats.network   = self.network
        stats.station   = self.station
        stats.location  = f"{hs_km:.0f}"[:2]   # source depth → location code
        stats.channel   = comp_name             # "ZDD", "RDD", …
        stats.delta     = dt
        stats.npts      = len(data)
        stats.starttime = starttime

        stats['geodetic'] = {
            'otime': starttime,
            'geodetic': [dist_km, 0.0, 180.0, 0.0],
            'event': [0.0, 0.0, 0.0],
            'arrivals': []  # ← store arrivals here
        }

        stats["hpulse96"] = {
            "distkm"  : dist_km,
            "distdg"  : dist_km / 111.195,
            "evdep"   : hs_km,
            "stelev"  : hr_km,
            "TP"      : tp,
            "TSV"     : tsv,
            "TSH"     : tsh,
            **ti,                    # SA, SC, SF, SL, SN, SR
            "model"   : mname,
            "cmpinc"  : _CMPINC[iszrt_val],
            "cmpaz"   : _CMPAZ[iszrt_val],
            "idva"    : self.idva,
            "pulse"   : self.pulse_type,
        }

        return Trace(data=data.copy(), header=stats)

    def _safe_slug(self, s: str) -> str:

        """
        Make a filesystem-safe token: keep alnum, dot, dash, underscore.
        Replace everything else with underscore.
        """

        return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")

    def _next_available_path(self, path: Path) -> Path:

        """
        If path exists, return path with __01, __02, ... appended before suffix.
        """

        if not path.exists():
            return path
        stem = path.stem
        suf = path.suffix
        k = 1
        while True:
            cand = path.with_name(f"{stem}__{k:02d}{suf}")
            if not cand.exists():
                return cand
            k += 1

    def write_traces_h5(self, st: Stream, outdir: str | Path,*, prefix: str = "",
                        include_starttime: bool = False) -> list[Path]:

        """
        Write each Trace in Stream to its own ObsPyH5 file (format="H5").

        Filename includes trace.id plus hpulse96 metadata:
          distkm, evdep (source depth), stelev (receiver depth)

        Returns list of written file Paths.
        """

        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)

        written: list[Path] = []

        for tr in st:
            hp = tr.stats.get("hpulse96", {}) or {}

            dist = hp.get("distkm", None)
            hs = hp.get("evdep", None)
            hr = hp.get("stelev", None)
            units = hp.get("idva", None)

            # Build metadata tags (only include if present)
            tags = []
            if units is not None:
                try:
                    units = int(units)
                except (TypeError, ValueError):
                    units = None

                if units == 0:
                    tags.append("disp")
                elif units == 1:
                    tags.append("vel")
                elif units == 2:
                    tags.append("acc")
                else:
                    tags.append(f"idva{units}")

            if include_starttime:
                # Useful if you have many otherwise-identical traces
                tags.append(f"t{tr.stats.starttime.timestamp:.3f}")

            base = self._safe_slug(tr.id)  # NET.STA.LOC.CHA
            if prefix:
                base = self._safe_slug(prefix) + "__" + base

            fname = base
            if tags:
                fname += "__" + "__".join(tags)
            fname += ".h5"

            path = self._next_available_path(outdir / fname)

            # Write one-trace Stream to H5
            tr_st = Stream([tr])
            tr_st.write(str(path), format="H5")

            written.append(path)

        return written

# ---------------------------------------------------------------------------
# Convenience one-liner
# ---------------------------------------------------------------------------

def process(grn_file: str, reader_fn, **kwargs) -> Stream:
    """
    Read a .grn file and run HPulse96 in a single call.

    Parameters
    ----------
    grn_file  : path to hspec96.grn
    reader_fn : your ``read_hspec96_grn`` callable
    **kwargs  : forwarded to ``HPulse96.__init__``

    Example
    -------
    from your_reader import read_hspec96_grn
    from hpulse96 import process
    st = process("hspec96.grn", read_hspec96_grn, pulse_type="triangular", idva=0)
    st.write("out.mseed", format="MSEED")
    """
    return HPulse96(**kwargs).run(reader_fn(grn_file))
