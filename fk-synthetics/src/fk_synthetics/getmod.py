"""
getmod.py
=========
Python re-implementation of the Fortran-77 subroutine ``getmod``
(Computer Programs in Seismology, R. B. Herrmann, Saint Louis University)
as found in igetmod.f.

Numerical fidelity notes
------------------------
* All layer-data arrays are stored as float32 (numpy), matching the
  Fortran ``real`` (REAL*4) declaration in ``common/isomod/``.
* ``refdep`` is a float32 scalar, matching the Fortran ``real refdep``.
* Header flags (iiso, iflsph, …) are plain Python int, matching
  Fortran INTEGER*4.
* The function signature mirrors the Fortran argument list exactly:
  rlun, mname, listmd → Python equivalents (rlun is unused; kept for
  API compatibility).

CPS model file format (11-line header + data)
----------------------------------------------
Line 01  "MODEL" or "MODEL.xx"  keyword (first 5 chars checked)
Line 02  Free-text title / model name
Line 03  ISOTROPIC | TRANSVERSELY ANISOTROPIC | ANISOTROPIC
Line 04  KGS  (kilometres / grams / seconds)
Line 05  FLAT EARTH | SPHERICAL EARTH
Line 06  1-D | 2-D | 3-D
Line 07  CONSTANT VELOCITY | VARIABLE VELOCITY
Lines 08-11  reserved (LINE08 … LINE11)
Line 12  column-header comment (skipped by Fortran via list-directed read)
Lines 13+  layer data, 10 columns per row (free format):
           H  VP  VS  RHO  QP  QS  ETAP  ETAS  FREFP  FREFS
           Negative H flags the reference-depth accumulation point.

Return value
------------
A ``CpsModel`` dataclass whose fields correspond 1-to-1 with the
Fortran common blocks ``/isomod/`` and ``/depref/`` plus the
scalar output arguments of getmod.

Usage
-----
    from getmod import getmod

    m = getmod("earth_model.txt", listmd=True)

    # Access layer arrays (float32 numpy arrays, 0-based indexing)
    print(m.d[:m.mmax])    # thicknesses
    print(m.a[:m.mmax])    # P-velocities
    print(m.b[:m.mmax])    # S-velocities
    print(m.rho[:m.mmax])  # densities

    # Scalar header fields
    print(m.iflsph)   # 0 flat, 1 spherical
    print(m.refdep)   # reference depth (km)
    print(m.ierr)     # 0 = success
"""

from __future__ import annotations
import sys
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Constants matching Fortran PARAMETER statements
# ---------------------------------------------------------------------------
NL: int = 200   # parameter (NL=200)  — maximum number of layers


# ---------------------------------------------------------------------------
# Return type  (mirrors Fortran common/isomod/ + scalar outputs of getmod)
# ---------------------------------------------------------------------------

@dataclass
class CpsModel:
    """
    Container for everything returned / populated by the Fortran getmod
    subroutine.

    Array layout
    ------------
    All arrays have length NL=200; only indices 0 … mmax-1 are valid.
    dtype is float32 to match Fortran REAL*4.

    Scalar flags
    ------------
    iunit   : 0 = km/g/s (KGS)
    iiso    : 0 = isotropic, 1 = transversely anisotropic, 2 = general
    iflsph  : 0 = flat earth, 1 = spherical earth
    idimen  : 1 = 1-D, 2 = 2-D, 3 = 3-D
    icnvel  : 0 = constant velocity, 1 = variable velocity
    ierr    : 0 OK, -1 file missing, -2 not a model file, -3 read error
    """
    # /isomod/ arrays (REAL*4 in Fortran → float32)
    d:     np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    a:     np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    b:     np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    rho:   np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    qa:    np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    qb:    np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    etap:  np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    etas:  np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    frefp: np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))
    frefs: np.ndarray = field(default_factory=lambda: np.zeros(NL, dtype=np.float32))

    # /depref/ scalar  (real refdep → float32)
    refdep: np.float32 = np.float32(0.0)

    # scalar output arguments of getmod
    mmax:   int = 0
    title:  str = ""
    iunit:  int = 0
    iiso:   int = 0
    iflsph: int = 0
    idimen: int = 1
    icnvel: int = 0
    ierr:   int = 0

    # internal: 1-based index of the layer at/above which refdep applies
    # (only used for the printed "-SURFACE-" marker)
    _irefdp: int = 0


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def getmod(
    mname:   str,
    rlun:    int  = 1,      # kept for API parity; ignored in Python
    listmd:  bool = False,
) -> CpsModel:
    """
    Read a CPS earth model file.

    Exact Python equivalent of the Fortran ``getmod`` subroutine
    (igetmod.f).  All decision logic, error codes, and array-population
    order are preserved line-for-line.

    Parameters
    ----------
    mname   : path to the model file (or 'stdin'/'STDIN' to read from
              standard input, matching the Fortran stdin branch)
    rlun    : logical unit number (ignored; kept for signature parity)
    listmd  : if True, print a formatted layer table to stdout
              (mirrors the Fortran ``listmd`` branch)

    Returns
    -------
    CpsModel instance with all fields populated.
    """
    m = CpsModel()

    # ------------------------------------------------------------------
    # Fortran lines 113-136: file existence check + open
    # ------------------------------------------------------------------
    m.ierr = 0

    use_stdin = mname[:5].lower() == "stdin"
    if use_stdin:
        fh = sys.stdin
    else:
        p = Path(mname)
        if not p.exists():
            # ierr = -1  (Fortran line 126)
            m.ierr = -1
            print("Model file does not exist", file=sys.stderr)
            return m
        fh = open(p, "r")

    try:
        lines = fh.readlines() if not use_stdin else fh.readlines()
    finally:
        if not use_stdin:
            fh.close()

    # Use a cursor so we replicate the sequential Fortran READ exactly
    cursor = 0

    def _read_line() -> str:
        """Return next non-exhausted line; empty string at EOF."""
        nonlocal cursor
        if cursor < len(lines):
            ln = lines[cursor].rstrip("\n")
            cursor += 1
            return ln
        return ""

    # ------------------------------------------------------------------
    # LINE 01 — keyword check
    # Fortran: read(lun,'(a)')ftype
    #          if(ftype(1:5).ne.'model' .and. ftype(1:5).ne.'MODEL')
    # ------------------------------------------------------------------
    ftype = _read_line()
    if ftype[:5] not in ("model", "MODEL", "Model"):
        # ierr = -2  (Fortran line 145)
        m.ierr = -2
        print("Model file is not in model format", file=sys.stderr)
        return m

    # ------------------------------------------------------------------
    # LINE 02 — title
    # Fortran: read(lun,'(a)')title
    # ------------------------------------------------------------------
    m.title = _read_line().strip()

    # ------------------------------------------------------------------
    # LINE 03 — isotropy flag
    # Fortran checks string(1:3) case-insensitively
    # ------------------------------------------------------------------
    s = _read_line()
    s3 = s[:3].upper()
    if   s3 == "ISO": m.iiso = 0
    elif s3 == "TRA": m.iiso = 1
    elif s3 == "ANI": m.iiso = 2
    # (no else: leaves iiso at dataclass default 0)

    # ------------------------------------------------------------------
    # LINE 04 — unit system
    # ------------------------------------------------------------------
    s = _read_line()
    if s[:3].upper() == "KGS":
        m.iunit = 0

    # ------------------------------------------------------------------
    # LINE 05 — flat / spherical
    # ------------------------------------------------------------------
    s = _read_line()
    s3 = s[:3].upper()
    if   s3 == "FLA": m.iflsph = 0
    elif s3 == "SPH": m.iflsph = 1

    # ------------------------------------------------------------------
    # LINE 06 — dimensionality
    # ------------------------------------------------------------------
    s = _read_line()
    s3 = s[:3].upper()
    if   s3 == "1-D": m.idimen = 1
    elif s3 == "2-D": m.idimen = 2
    elif s3 == "3-D": m.idimen = 3

    # ------------------------------------------------------------------
    # LINE 07 — constant / variable velocity
    # ------------------------------------------------------------------
    s = _read_line()
    s3 = s[:3].upper()
    if   s3 == "CON": m.icnvel = 0
    elif s3 == "VAR": m.icnvel = 1

    # ------------------------------------------------------------------
    # LINES 08-11 — reserved; read and discard
    # Fortran: do 900 i=8,11 / read(lun,'(a)')string / 900 continue
    # ------------------------------------------------------------------
    for _ in range(4):   # i = 8, 9, 10, 11
        _read_line()

    # ------------------------------------------------------------------
    # LINE 12 — column-header comment; read and discard
    # Fortran: read(lun,'(a)')string
    # ------------------------------------------------------------------
    _read_line()

    # ------------------------------------------------------------------
    # LINES 13+ — layer data (isotropic only branch)
    # Fortran: if(iiso.eq.0) then
    #   1000 j = mmax+1
    #        read(lun,*,err=9000,end=9000) d(j),a(j),b(j),rho(j),
    #            qa(j),qb(j),etap(j),etas(j),frefp(j),frefs(j)
    #        if(d(j).lt.0.0) d(j)=-d(j); refdep+=d(j); irefdp=j
    #        mmax = j
    #        go to 1000
    #   9000 continue
    # ------------------------------------------------------------------
    mmax   = 0
    refdep = np.float32(0.0)
    irefdp = 0

    if m.iiso == 0:
        for raw in lines[cursor:]:
            raw_stripped = raw.strip()
            # blank lines are silently skipped (Fortran list-directed READ
            # would advance to the next non-blank token)
            if not raw_stripped:
                continue
            # Fortran err= / end= branch → stop reading
            try:
                vals = raw_stripped.split()
                if len(vals) < 10:
                    break                   # mirrors Fortran err=9000
                j = mmax                   # 0-based (Fortran: j = mmax+1 then 1-based)
                # Store in float32 to match Fortran REAL*4 precision
                m.d[j]     = np.float32(vals[0])
                m.a[j]     = np.float32(vals[1])
                m.b[j]     = np.float32(vals[2])
                m.rho[j]   = np.float32(vals[3])
                m.qa[j]    = np.float32(vals[4])
                m.qb[j]    = np.float32(vals[5])
                m.etap[j]  = np.float32(vals[6])
                m.etas[j]  = np.float32(vals[7])
                m.frefp[j] = np.float32(vals[8])
                m.frefs[j] = np.float32(vals[9])
                # Negative thickness → reference-depth accumulation
                # Fortran lines 223-227:
                #   if(d(j).lt.0.0) d(j)=-d(j); refdep+=d(j); irefdp=j
                if m.d[j] < np.float32(0.0):
                    m.d[j]  = -m.d[j]
                    refdep  = refdep + m.d[j]   # float32 + float32
                    irefdp  = j + 1              # 1-based for display
                mmax += 1
            except (ValueError, IndexError):
                break                       # mirrors Fortran err=9000

    # ------------------------------------------------------------------
    # Post-loop checks (Fortran lines 236-249)
    # ------------------------------------------------------------------
    if mmax > 0:
        m.ierr  = 0
    else:
        m.ierr  = -3
        print("Error in model file", file=sys.stderr)

    m.mmax    = mmax
    m.refdep  = refdep
    m._irefdp = irefdp

    # ------------------------------------------------------------------
    # Optional listing (Fortran lines 237-244)
    # Fortran formats:
    #   1  ' LAYER             H      P-VEL     S-VEL   DENSITY  '
    #   2  ' ',i5,5x,4g11.4
    #   3  ' ','-SURFACE ','- - - - - ',...
    # ------------------------------------------------------------------
    if listmd and mmax > 0:
        print(" LAYER             H      P-VEL     S-VEL   DENSITY  ")
        for i in range(mmax):
            # Fortran format 2:  ' ',i5,5x,4g11.4
            # g11.4 = general float, width 11, 4 significant digits
            print(
                f"  {i+1:5d}     "
                f"{m.d[i]:11.4g}"
                f"{m.a[i]:11.4g}"
                f"{m.b[i]:11.4g}"
                f"{m.rho[i]:11.4g}"
            )
            # Fortran: if(i.eq.irefdp) write(LOT,3)  — 1-based i vs irefdp
            if (i + 1) == irefdp:
                print(
                    "  -SURFACE - - - - - - - - - - - - - - - - - - - -"
                )

    return m


# ---------------------------------------------------------------------------
# Convenience: build TI elastic moduli from the isotropic isomod arrays
# ---------------------------------------------------------------------------

def iso_to_ti(m: CpsModel) -> dict:
    """
    Convert the isotropic velocities stored in a CpsModel to
    transversely-isotropic elastic moduli (Love notation A, C, F, L, N).

    For an isotropic medium:
        A = C = rho * vp^2
        L = N = rho * vs^2
        F = A - 2*L   (= lambda,  the Lamé first parameter)

    All output arrays are float32 and have length NL; only the
    first mmax entries are meaningful.

    Returns a dict with keys: TD, TA, TC, TF, TL, TN, TRho,
    tqa, tqb, tetap, tetas, tfrefp, tfrefs.
    """
    n = m.mmax
    TD    = m.d[:n].copy()
    TRho  = m.rho[:n].copy()
    vp2   = m.a[:n].astype(np.float64) ** 2
    vs2   = m.b[:n].astype(np.float64) ** 2
    rho64 = TRho.astype(np.float64)

    TA = (rho64 * vp2).astype(np.float32)
    TC = TA.copy()
    TL = (rho64 * vs2).astype(np.float32)
    TN = TL.copy()
    TF = (rho64 * (vp2 - 2.0 * vs2)).astype(np.float32)

    # Pad back to NL
    def _pad(arr):
        out = np.zeros(NL, dtype=np.float32)
        out[:n] = arr
        return out

    return dict(
        TD=_pad(TD), TA=_pad(TA), TC=_pad(TC),
        TF=_pad(TF), TL=_pad(TL), TN=_pad(TN),
        TRho=_pad(TRho),
        tqa   =m.qa.copy(),
        tqb   =m.qb.copy(),
        tetap =m.etap.copy(),
        tetas =m.etas.copy(),
        tfrefp=m.frefp.copy(),
        tfrefs=m.frefs.copy(),
    )


# ---------------------------------------------------------------------------
# CLI  (python getmod.py earth_model.txt)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="getmod",
        description="Read and display a CPS earth model file.",
    )
    parser.add_argument("model", help="Path to CPS model file")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress layer listing")
    args = parser.parse_args()

    result = getmod(args.model, listmd=not args.quiet)
    if result.ierr == 0:
        print(f"\nModel : {result.title}")
        print(f"Layers: {result.mmax}")
        print(f"Type  : {['ISOTROPIC','TRANSVERSE ANISOTROPIC','ANISOTROPIC'][result.iiso]}")
        print(f"Earth : {'SPHERICAL' if result.iflsph else 'FLAT'}")
        print(f"Refdep: {result.refdep:.4f} km")
    else:
        print(f"Error: ierr = {result.ierr}", file=sys.stderr)
        raise SystemExit(1)
