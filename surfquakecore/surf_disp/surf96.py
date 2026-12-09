"""
surf96_professional.py

A more "CPS-mapped" Python implementation of the SURF96 dispersion workflow.

Goals
-----
- Mirror CPS/SURF96 *workflow* as closely as practical in pure Python:
  - mode tracking across periods (reduce mode jumping)
  - directional bracketing for reversed dispersion
  - hybrid refinement (bisection + Neville-style interpolation) similar to CPS `nevill`
  - Love (SH) secular function ported from CPS `dltar1` (with normalization)
  - Rayleigh (P–SV) secular function using the Dunkin 5×5 compound matrix formulation
  - Group velocity via CPS finite-difference formula (perturbed periods)
  - One top water layer supported (vs[0] <= 0), consistent with CPS:
      * Love ignores the water layer
      * Rayleigh includes water contribution

What is still not identical to CPS
----------------------------------
- This is still a teaching/portable implementation; CPS is battle-tested Fortran.
- Some edge-case overflow control and special conventions are simplified.
- Multi-mode extraction is implemented, but true CPS behavior depends on the full
  control logic and exact floating-point behavior.

Usage (quick)
-------------
    model = LayeredModel(h, vp, vs, rho)
    solver = Surf96Solver(model, iflsph=0)
    out = solver.dispersion(periods, wave="rayleigh", nmodes=1, igr=0, return_group=True)

Outputs include phase (and optionally group) velocities, plus state diagnostics.

"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List


# ---------------------------
# 1) Model definition
# ---------------------------

@dataclass
class LayeredModel:
    """
    1-D layered isotropic model.

    h   : thickness array for layers ABOVE halfspace (km), length N-1
    vp  : P-wave velocity for all layers incl halfspace (km/s), length N
    vs  : S-wave velocity for all layers incl halfspace (km/s), length N
          (vs can be 0 for a top water layer; CPS supports one fluid layer on top)
    rho : density for all layers incl halfspace (same length N)

    Conventions:
      - Layers 0..N-2 are finite layers with thickness h[i]
      - Layer N-1 is halfspace (infinite thickness)
    """
    h: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    rho: np.ndarray

    def __post_init__(self):
        self.h = np.asarray(self.h, dtype=float)
        self.vp = np.asarray(self.vp, dtype=float)
        self.vs = np.asarray(self.vs, dtype=float)
        self.rho = np.asarray(self.rho, dtype=float)

        if self.vp.shape != self.vs.shape or self.vp.shape != self.rho.shape:
            raise ValueError("vp, vs, rho must have same shape")
        if self.h.size != self.vp.size - 1:
            raise ValueError("h must be length len(vp)-1 (no thickness for halfspace)")
        if np.any(self.vp <= 0):
            raise ValueError("vp must be > 0")
        if np.any(self.rho <= 0):
            raise ValueError("rho must be > 0")

    @property
    def nlayer(self) -> int:
        return int(self.vp.size)


# ---------------------------
# 2) CPS-like spherical flattening (optional)
# ---------------------------

def cps_sphere_flatten(model: LayeredModel, ifunc: int, iflag: int,
                      _state: Optional[Dict] = None) -> Tuple[LayeredModel, Dict]:
    """
    Port of CPS `sphere(ifunc, iflag)` behavior (simplified but consistent).

    Parameters
    ----------
    ifunc : 1 Love, 2 Rayleigh
    iflag : 0 initialize transform and store originals, 1 apply density mapping
    _state : dict used to carry saved arrays between calls, like COMMON/SAVE.

    Returns
    -------
    model_flat : LayeredModel (modified in place style, but returned new)
    state : dict carrying dtp, rtp, btp, dhalf, etc.

    Notes
    -----
    CPS procedure (Russell/Herrmann 2007 revision):
    - Earth flattening uses layer midpoints:
        z0 = a * ln(a/r0), z1 = a * ln(a/r1), d = z1 - z0
        TMP = (2a)/(r0+r1)
        vp,vs scaled by TMP; btp(i)=TMP
    - density mapping differs for Love vs Rayleigh:
        rho = rtp * btp**(-5)  for Love
        rho = rtp * btp**(-2.275) for Rayleigh
    """
    if _state is None:
        _state = {}

    a_earth = 6370.0  # km, CPS constant

    h = model.h.copy()
    vp = model.vp.copy()
    vs = model.vs.copy()
    rho = model.rho.copy()

    n = model.nlayer
    # Create full thickness array like CPS uses (including last control slot)
    d = np.zeros(n, dtype=float)
    d[:n-1] = h
    d[n-1] = 0.0

    if iflag == 0:
        # Save originals
        _state["dtp"] = d.copy()
        _state["rtp"] = rho.copy()
        _state["btp"] = np.ones(n, dtype=float)

        # Flatten
        dr = 0.0
        r0 = a_earth
        d[n-1] = 1.0  # CPS control ignore
        for i in range(n):
            dr += d[i]
            r1 = a_earth - dr
            z0 = a_earth * np.log(a_earth / r0)
            z1 = a_earth * np.log(a_earth / r1)
            d[i] = z1 - z0
            tmp = (2.0 * a_earth) / (r0 + r1)  # midpoint scaling
            vp[i] *= tmp
            vs[i] *= tmp
            _state["btp"][i] = tmp
            r0 = r1
        _state["dhalf"] = float(d[n-1])
        d[n-1] = 0.0

    else:
        # Restore last thickness control
        if "dhalf" in _state:
            d[n-1] = _state["dhalf"]
        # Apply density mapping for the chosen wave type
        btp = _state.get("btp", np.ones(n, dtype=float))
        rtp = _state.get("rtp", rho.copy())
        if ifunc == 1:
            rho = rtp * (btp ** (-5.0))
        else:
            rho = rtp * (btp ** (-2.275))
        d[n-1] = 0.0

    model_flat = LayeredModel(h=d[:n-1], vp=vp, vs=vs, rho=rho)
    return model_flat, _state


# ---------------------------
# 3) Secular functions: Love (SH) and Rayleigh (P–SV)
# ---------------------------

def dltar1_love_CPS(model: LayeredModel, wvno: float, omega: float) -> float:
    """
    CPS-like Love secular function (port of SRFDIS/SURF96 dltar1).

    This returns e1 at the surface after Haskell-Thompson SH stacking,
    with per-layer normalization to control overflow.

    Water layer:
      CPS ignores top water layer for Love waves (llw=2). Here we skip layers
      with vs<=0 from the top, consistent with CPS assumption of at most one.
    """
    n = model.nlayer
    vs = model.vs
    rho = model.rho

    # Determine llw (lowest index to include when stacking)
    llw = 0
    if vs[0] <= 0.0:
        llw = 1

    beta1 = float(vs[-1])
    rho1 = float(rho[-1])
    if beta1 <= 0.0:
        return 1.0

    xkb = omega / beta1
    wvnop = wvno + xkb
    wvnom = abs(wvno - xkb)
    rb = np.sqrt(wvnop * wvnom + 0j)
    e1 = rho1 * rb
    e2 = 1.0 / (beta1 * beta1)

    for m in range(n - 2, llw - 1, -1):
        beta1 = float(vs[m])
        rho1 = float(rho[m])
        xmu = rho1 * beta1 * beta1
        xkb = omega / beta1
        wvnop = wvno + xkb
        wvnom = abs(wvno - xkb)
        rb = np.sqrt(wvnop * wvnom + 0j)

        q = float(model.h[m]) * rb

        if wvno < xkb:
            sinq = np.sin(q)
            y = sinq / rb
            z = -rb * sinq
            cosq = np.cos(q)
        elif wvno == xkb:
            cosq = 1.0 + 0j
            y = float(model.h[m]) + 0j
            z = 0.0 + 0j
        else:
            fac = 0.0
            if np.real(q) < 16.0:
                fac = np.exp(-2.0 * q)
            cosq = 0.5 * (1.0 + fac)
            sinq = 0.5 * (1.0 - fac)
            y = sinq / rb
            z = rb * sinq

        e10 = e1 * cosq + e2 * xmu * z
        e20 = e1 * y / xmu + e2 * cosq

        xnor = max(abs(e10), abs(e20))
        if xnor < 1e-40:
            xnor = 1.0
        e1 = e10 / xnor
        e2 = e20 / xnor

    return float(np.real(e1))


def _var(p, q, ra, rb, wvno, xka, xkb, dpth):
    """
    CPS/SURF96 'var' concept: compute normalized trig/hyperbolic terms and
    cross products required for compound matrix formulation.
    """
    pex = 0.0
    sex = 0.0

    if wvno < xka:
        sinp = np.sin(p)
        w = sinp / ra
        x = -ra * sinp
        cosp = np.cos(p)
    elif wvno == xka:
        cosp = 1.0 + 0j
        w = dpth + 0j
        x = 0.0 + 0j
    else:
        pex = float(np.real(p))
        fac = 0.0
        if np.real(p) < 16.0:
            fac = np.exp(-2.0 * p)
        cosp = 0.5 * (1.0 + fac)
        sinp = 0.5 * (1.0 - fac)
        w = sinp / ra
        x = ra * sinp

    if wvno < xkb:
        sinq = np.sin(q)
        y = sinq / rb
        z = -rb * sinq
        cosq = np.cos(q)
    elif wvno == xkb:
        cosq = 1.0 + 0j
        y = dpth + 0j
        z = 0.0 + 0j
    else:
        sex = float(np.real(q))
        fac = 0.0
        if np.real(q) < 16.0:
            fac = np.exp(-2.0 * q)
        cosq = 0.5 * (1.0 + fac)
        sinq = 0.5 * (1.0 - fac)
        y = sinq / rb
        z = rb * sinq

    exa = pex + sex
    a0 = 0.0
    if exa < 60.0:
        a0 = float(np.exp(-exa))

    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z

    # normalize S terms relative to P exponent
    qmp = sex - pex
    fac = 0.0
    if qmp > -40.0:
        fac = float(np.exp(qmp))
    cosq = cosq * fac
    y = y * fac
    z = z * fac

    return w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


def _dnka(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz):
    """CPS/SURF96 'dnka': Dunkin 5×5 matrix."""
    one = 1.0
    two = 2.0
    gamm1 = gam - one
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1
    rho2 = rho * rho
    a0pq = a0 - cpcq

    ca = np.zeros((5, 5), dtype=complex)

    ca[0, 0] = cpcq - two * gmgm1 * a0pq - gmgmk * xz - wvno2 * gm1sq * wy
    ca[0, 1] = (wvno2 * cpy - cqx) / rho
    ca[0, 2] = -(twgm1 * a0pq + gammk * xz + wvno2 * gamm1 * wy) / rho
    ca[0, 3] = (cpz - wvno2 * cqw) / rho
    ca[0, 4] = -(two * wvno2 * a0pq + xz + wvno2 * wvno2 * wy) / rho2

    ca[1, 0] = (gmgmk * cpz - gm1sq * cqw) * rho
    ca[1, 1] = cpcq
    ca[1, 2] = gammk * cpz - gamm1 * cqw
    ca[1, 3] = -wz
    ca[1, 4] = ca[0, 3]

    ca[3, 0] = (gm1sq * cpy - gmgmk * cqx) * rho
    ca[3, 1] = -xy
    ca[3, 2] = gamm1 * cpy - gammk * cqx
    ca[3, 3] = ca[1, 1]
    ca[3, 4] = ca[0, 1]

    ca[4, 0] = -(two * gmgmk * gm1sq * a0pq + gmgmk * gmgmk * xz + gm1sq * gm1sq * wy) * rho2
    ca[4, 1] = ca[3, 0]
    ca[4, 2] = -(gammk * gamm1 * twgm1 * a0pq + gam * gammk * gammk * xz + gamm1 * gm1sq * wy) * rho
    ca[4, 3] = ca[1, 0]
    ca[4, 4] = ca[0, 0]

    t = -two * wvno2
    ca[2, 0] = t * ca[4, 2]
    ca[2, 1] = t * ca[3, 2]
    ca[2, 2] = a0 + two * (cpcq - ca[0, 0])
    ca[2, 3] = t * ca[1, 2]
    ca[2, 4] = t * ca[0, 2]

    return ca


def _normc(vec):
    t1 = np.max(np.abs(vec))
    if t1 < 1e-40:
        t1 = 1.0
    return vec / t1


def dltar4_rayleigh_CPS(model: LayeredModel, wvno: float, omega: float) -> float:
    """
    CPS-like Rayleigh secular function (port of SRFDIS/SURF96 dltar4).
    """
    if omega < 1e-4:
        omega = 1e-4

    n = model.nlayer
    vp = model.vp
    vs = model.vs
    rho = model.rho

    llw = 0
    if vs[0] <= 0.0:
        llw = 1

    wvno2 = wvno * wvno

    # Halfspace
    a_hs = float(vp[-1])
    b_hs = float(vs[-1])
    rho_hs = float(rho[-1])
    if b_hs <= 0.0:
        return 1.0

    xka = omega / a_hs
    xkb = omega / b_hs
    ra = np.sqrt((wvno + xka) * abs(wvno - xka) + 0j)
    rb = np.sqrt((wvno + xkb) * abs(wvno - xkb) + 0j)
    t = b_hs / omega

    gammk = 2.0 * t * t
    gam = gammk * wvno2
    gamm1 = gam - 1.0

    e = np.zeros(5, dtype=complex)
    e[0] = rho_hs * rho_hs * (gamm1 * gamm1 - gam * gammk * ra * rb)
    e[1] = -rho_hs * ra
    e[2] = rho_hs * (gamm1 - gammk * ra * rb)
    e[3] = rho_hs * rb
    e[4] = wvno2 - ra * rb

    for m in range(n - 2, llw - 1, -1):
        a = float(vp[m])
        b = float(vs[m])
        rho_m = float(rho[m])
        dpth = float(model.h[m])

        xka = omega / a
        xkb = omega / b
        t = b / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2

        ra = np.sqrt((wvno + xka) * abs(wvno - xka) + 0j)
        rb = np.sqrt((wvno + xkb) * abs(wvno - xkb) + 0j)

        p = ra * dpth
        q = rb * dpth

        w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = _var(
            p, q, ra, rb, wvno, xka, xkb, dpth
        )
        ca = _dnka(wvno2, gam, gammk, rho_m, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz)

        ee = np.zeros(5, dtype=complex)
        for i in range(5):
            ee[i] = np.dot(e, ca[:, i])

        e = _normc(ee)

    # Water layer correction if present
    if llw == 1:
        a = float(vp[0])
        rho_w = float(rho[0])
        dpth = float(model.h[0])

        xka = omega / a
        ra = np.sqrt((wvno + xka) * abs(wvno - xka) + 0j)
        p = ra * dpth
        znul = 1e-5

        w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = _var(
            p, znul, ra, znul, wvno, xka, znul, dpth
        )
        w0 = -rho_w * w
        val = cosp * e[0] + w0 * e[1]
        return float(np.real(val))

    return float(np.real(e[0]))


# ---------------------------
# 4) Root bracketing and refinement (CPS-style)
# ---------------------------

class RootFinder:
    """
    Bracket + refine roots similar to CPS getsol/nevill behavior.

    We implement:
      - directional stepping (idir) based on sign history
      - hybrid refinement: interval halving + Neville-style interpolation
        (CPS uses Neville once region is suitable)
    """

    def __init__(self, dc: float, betmx: float):
        self.dc = float(abs(dc))
        self.betmx = float(betmx)
        self.del1st: Optional[float] = None

    def _half(self, omega, ifunc, model, c1, c2, secular):
        c3 = 0.5 * (c1 + c2)
        wvno = omega / c3
        del3 = secular(model, wvno, omega)
        return c3, del3

    def _nevill(self, t, c1, c2, del1, del2, ifunc, model, secular, twopi=2*np.pi):
        omega = twopi / t
        # initial half step
        c3, del3 = self._half(omega, ifunc, model, c1, c2, secular)
        nev = 1
        nctrl = 1
        x = np.zeros(20, dtype=float)
        y = np.zeros(20, dtype=float)
        m = 1

        while True:
            nctrl += 1
            if nctrl >= 100:
                return c3

            if (c3 < min(c1, c2)) or (c3 > max(c1, c2)):
                nev = 0
                c3, del3 = self._half(omega, ifunc, model, c1, c2, secular)

            s13 = del1 - del3
            s32 = del3 - del2

            # update bracket
            if np.sign(del3) * np.sign(del1) < 0:
                c2, del2 = c3, del3
            else:
                c1, del1 = c3, del3

            if abs(c1 - c2) <= 1e-6 * abs(c1):
                return c3

            if np.sign(s13) != np.sign(s32):
                nev = 0

            ss1 = abs(del1)
            ss2 = abs(del2)
            s1 = 0.01 * ss1
            s2 = 0.01 * ss2

            if (s1 > ss2) or (s2 > ss1) or (nev == 0):
                c3, del3 = self._half(omega, ifunc, model, c1, c2, secular)
                nev = 1
                m = 1
            else:
                if nev == 2:
                    x[m] = c3
                    y[m] = del3
                else:
                    x[0], y[0] = c1, del1
                    x[1], y[1] = c2, del2
                    m = 1

                # Neville interpolation solving for x(y=0)
                mm = min(m, 10)
                x_work = x.copy()
                y_work = y.copy()
                x_work[mm] = c3
                y_work[mm] = del3

                ok = True
                for kk in range(mm):
                    j = mm - kk - 1
                    denom = y_work[mm] - y_work[j]
                    if abs(denom) < 1e-10 * abs(y_work[mm]):
                        ok = False
                        break
                    x_work[j] = (-y_work[j] * x_work[j+1] + y_work[mm] * x_work[j]) / denom

                if not ok:
                    c3, del3 = self._half(omega, ifunc, model, c1, c2, secular)
                    nev = 1
                    m = 1
                else:
                    c3 = x_work[0]
                    wvno = omega / c3
                    del3 = secular(model, wvno, omega)
                    nev = 2
                    m = min(m + 1, 10)

    def getsol(self, t, c1, clow, cm, ifunc, model, secular, ifirst, twopi=2*np.pi):
        """
        CPS-like bracketing with directional control and refinement.
        Returns (success, c_root).
        """
        omega = twopi / t
        wvno = omega / c1
        del1 = secular(model, wvno, omega)

        if ifirst:
            self.del1st = del1
        del1st = self.del1st if self.del1st is not None else del1

        plmn = np.sign(del1st) * np.sign(del1)

        if ifirst:
            idir = +1
        else:
            idir = +1 if plmn >= 0 else -1

        ccur = c1
        dcur = del1

        while True:
            c2 = ccur + self.dc if idir > 0 else ccur - self.dc

            if c2 <= clow:
                idir = +1
                ccur = clow
                # continue loop to step upward
                continue

            if c2 <= clow:
                continue

            wvno = omega / c2
            del2 = secular(model, wvno, omega)

            if np.sign(dcur) != np.sign(del2):
                # refine root
                cn = self._nevill(t, ccur, c2, dcur, del2, ifunc, model, secular, twopi=twopi)
                if cn > self.betmx:
                    return False, np.nan
                return True, float(cn)

            ccur, dcur = c2, del2

            if ccur < cm:
                return False, np.nan
            if ccur >= (self.betmx + self.dc):
                return False, np.nan


# ---------------------------
# 5) Main solver: CPS-mapped looping over modes and periods
# ---------------------------

def _cps_start_values(model: LayeredModel) -> Tuple[float, float, float]:
    """
    CPS starting values for the root search, shared by Surf96Solver and
    dispersion_many: (betmn, betmx, cc1) with cc1 the initial phase velocity.
    """
    betmx = -1e20
    betmn = 1e20
    jmn = 0
    jsol = 1

    for i in range(model.nlayer):
        if model.vs[i] > 0.01 and model.vs[i] < betmn:
            betmn = model.vs[i]
            jmn = i
            jsol = 1
        elif model.vs[i] <= 0.01 and model.vp[i] < betmn:
            betmn = model.vp[i]
            jmn = i
            jsol = 0
        if model.vs[i] > betmx:
            betmx = model.vs[i]

    # Starting phase velocity estimate (CPS uses gtsolh or betmn for water)
    if jsol == 0:
        cc1 = betmn
    else:
        # very small port of gtsolh root for halfspace Rayleigh estimate:
        # for our purposes, keep it simple: start just below Vs of min layer
        cc1 = 0.95 * betmn

    cc1 = 0.95 * cc1
    cc1 = 0.90 * cc1
    return float(betmn), float(betmx), float(cc1)


class Surf96Solver:
    """
    Professional-ish SURF96-like solver.

    Parameters map to CPS style:
      iflsph: 0 flat, 1 spherical flattening
      iwave: 1 Love, 2 Rayleigh
      mode: number of modes (fundamental=1, etc.)
      igr: 0 phase, >0 group

    We expose a higher level API with wave="love"/"rayleigh" and nmodes.
    """

    def __init__(self, model: LayeredModel, iflsph: int = 0, backend: str = "auto"):
        """
        backend : "auto"   - Numba-compiled kernel (surf96_numba) if numba is
                             importable, else the pure-Python reference
                  "numba"  - require the compiled kernel
                  "python" - pure-Python reference implementation (this file)
        """
        self.model0 = model
        self.iflsph = int(iflsph)
        backend = str(backend).lower()
        if backend not in ("auto", "numba", "python"):
            raise ValueError("backend must be 'auto', 'numba' or 'python'")
        if backend in ("auto", "numba"):
            try:
                from surfquakecore.surf_disp import surf96_numba  # noqa: F401
                backend = "numba"
            except ImportError:
                if backend == "numba":
                    raise
                backend = "python"
        self.backend = backend

    def _prepare_model(self, ifunc: int) -> LayeredModel:
        if self.iflsph != 1:
            return self.model0

        # CPS calls sphere(0,0) once, then sphere(ifunc,1) per wave type.
        state = {}
        m1, state = cps_sphere_flatten(self.model0, ifunc=0, iflag=0, _state=state)
        m2, state = cps_sphere_flatten(m1, ifunc=ifunc, iflag=1, _state=state)
        return m2

    def _secular(self, ifunc: int):
        if ifunc == 1:
            return lambda model, wvno, omega: dltar1_love_CPS(model, wvno, omega)
        else:
            return lambda model, wvno, omega: dltar4_rayleigh_CPS(model, wvno, omega)

    def dispersion(self,
                   periods: np.ndarray,
                   wave: str = "rayleigh",
                   nmodes: int = 1,
                   igr: int = 0,
                   ddc: float = 0.005,
                   sone: float = 1.5,
                   hfrac: float = 0.005,
                   return_group: bool = False) -> Dict:
        """
        Compute phase (and optionally group) velocities with CPS-like mode tracking.

        Returns a dict:
          phase: (nmodes, nper) array (NaN where not found)
          group: (nmodes, nper) array or None
          state: diagnostic dict (per-mode last success, etc.)
        """
        periods = np.asarray(periods, dtype=float)
        nper = periods.size
        nmodes = int(nmodes)
        igr = int(igr)
        ifunc = 1 if wave.lower().startswith("lov") else 2

        model = self._prepare_model(ifunc)
        secular = self._secular(ifunc)

        betmn, betmx, cc1 = _cps_start_values(model)
        cc = float(cc1)
        dc = abs(float(ddc))
        one = 1e-2
        onea = float(sone) if sone >= 0.01 else 2.0

        phase = np.full((nmodes, nper), np.nan, dtype=float)
        group = np.full((nmodes, nper), np.nan, dtype=float) if return_group else None

        # group velocity uses perturbed periods per CPS
        if return_group:
            Ta = periods / (1.0 + hfrac)
            Tb = periods / (1.0 - hfrac)

        # CPS mode tracking arrays (c and cb)
        cb = np.zeros((nmodes, nper), dtype=float)

        state0 = {
            "ifunc": ifunc,
            "iflsph": self.iflsph,
            "nmodes": nmodes,
            "nper": nper,
            "ddc": dc,
            "sone": onea,
            "hfrac": hfrac,
            "betmn": betmn,
            "betmx": betmx,
            "backend": self.backend,
            "last_success_index": [-1] * nmodes,
            "failed_from_index": [None] * nmodes,
        }
        state = state0

        if self.backend == "numba":
            from surfquakecore.surf_disp.surf96_numba import dispersion_kernel
            ph, gr, last_ok, failed = dispersion_kernel(
                np.ascontiguousarray(periods, dtype=np.float64), nmodes, ifunc,
                np.ascontiguousarray(model.h, dtype=np.float64),
                np.ascontiguousarray(model.vp, dtype=np.float64),
                np.ascontiguousarray(model.vs, dtype=np.float64),
                np.ascontiguousarray(model.rho, dtype=np.float64),
                float(cc), float(dc), float(onea), float(betmx),
                bool(return_group), float(hfrac))
            state["last_success_index"] = [int(v) for v in last_ok]
            state["failed_from_index"] = [None if v < 0 else int(v) for v in failed]
            return {"periods": periods, "phase": ph,
                    "group": gr if return_group else None, "state": state}

        # Per mode solve (pure-Python reference)

        for iq in range(nmodes):
            rf = RootFinder(dc=dc, betmx=betmx)
            cm = cc  # minimum possible solution baseline (CPS uses cm=cc initially)
            ift = nper + 999  # first failure index sentinel

            for k in range(nper):
                if k >= ift:
                    break

                t1 = float(periods[k])

                # initial guess strategy (ported from CPS logic)
                if k == 0 and iq == 0:
                    c1 = cc
                    clow = cc
                    ifirst = True
                elif k == 0 and iq > 0:
                    # start above previous mode at this period
                    prev = phase[iq - 1, 0]
                    c1 = (prev if np.isfinite(prev) else cc) + one * dc
                    clow = c1
                    ifirst = True
                elif k > 0 and iq > 0:
                    ifirst = False
                    prev_mode_here = phase[iq - 1, k]
                    clow = (prev_mode_here if np.isfinite(prev_mode_here) else phase[iq - 1, k-1]) + one * dc
                    c1 = phase[iq, k - 1]
                    if not np.isfinite(c1):
                        c1 = clow
                    if c1 < clow:
                        c1 = clow
                else:  # k>0 and iq==0
                    ifirst = False
                    c1 = phase[iq, k - 1] - onea * dc
                    if not np.isfinite(c1):
                        c1 = cc
                    clow = cm

                ok, root = rf.getsol(t1, c1, clow, cm, ifunc, model, secular, ifirst)
                if not ok:
                    ift = k
                    state["failed_from_index"][iq] = k
                    break

                phase[iq, k] = root
                state["last_success_index"][iq] = k

                if return_group:
                    # Solve at perturbed periods for group velocity
                    tA = float(Ta[k])
                    tB = float(Tb[k])

                    okA, cA = rf.getsol(tA, root, clow, cm, ifunc, model, secular, False)
                    okB, cB = rf.getsol(tB, root, clow, cm, ifunc, model, secular, False)

                    if okA and okB and np.isfinite(cA) and np.isfinite(cB):
                        denom = (1.0 / (tA * cA)) - (1.0 / (tB * cB))
                        numer = (1.0 / tA) - (1.0 / tB)
                        if denom != 0.0 and np.isfinite(denom) and np.isfinite(numer):
                            group[iq, k] = numer / denom

            # CPS would fill remainder with zeros; we use NaN (more Pythonic).
            # You can postprocess NaN->0 if you need file-format compatibility.

        return {"periods": periods, "phase": phase, "group": group, "state": state}


# ---------------------------
# 5b) Many models at once (parallel)
# ---------------------------

def dispersion_many(models: List[LayeredModel],
                    periods: np.ndarray,
                    wave: str = "rayleigh",
                    nmodes: int = 1,
                    ddc: float = 0.005,
                    sone: float = 1.5,
                    hfrac: float = 0.005,
                    return_group: bool = False,
                    iflsph: int = 0,
                    backend: str = "auto",
                    n_threads: Optional[int] = None) -> Dict:
    """
    Dispersion curves for many models, e.g. inside an inversion.

    With the Numba backend the models are distributed over CPU cores
    (numba prange); each model is solved by exactly the same compiled code
    as Surf96Solver(model).dispersion(...), so the curves are identical to
    calling it model by model.  Models may have different numbers of layers.

    Parameters
    ----------
    models    : list of LayeredModel
    periods, wave, nmodes, ddc, sone, hfrac, return_group :
                as in Surf96Solver.dispersion (same periods for every model)
    iflsph    : 0 flat, 1 spherical flattening (applied to every model)
    backend   : "auto" (Numba if available), "numba" or "python"
                ("python" loops over the pure-Python reference, no parallelism)
    n_threads : number of threads (default: numba's default, all cores)

    Returns
    -------
    dict with
      phase : (nmodels, nmodes, nper) array, NaN where no root was found
      group : same shape, or None if return_group is False
      state : list of per-model state dicts (as Surf96Solver.dispersion)
    """
    models = list(models)
    if not models:
        raise ValueError("models is empty")
    periods = np.asarray(periods, dtype=float)
    nmodes = int(nmodes)
    ifunc = 1 if wave.lower().startswith("lov") else 2
    dc = abs(float(ddc))
    onea = float(sone) if sone >= 0.01 else 2.0

    probe = Surf96Solver(models[0], iflsph, backend=backend)
    if probe.backend == "python":
        outs = [Surf96Solver(m, iflsph, backend="python").dispersion(
                    periods, wave, nmodes, ddc=ddc, sone=sone, hfrac=hfrac,
                    return_group=return_group) for m in models]
        return {"periods": periods,
                "phase": np.stack([o["phase"] for o in outs]),
                "group": np.stack([o["group"] for o in outs]) if return_group else None,
                "state": [o["state"] for o in outs]}

    import numba
    from surfquakecore.surf_disp.surf96_numba import dispersion_batch_kernel

    # flatten (if asked) and CPS start values per model, then pack (padded)
    prepared = [Surf96Solver(m, iflsph, backend="python")._prepare_model(ifunc) for m in models]
    nmod = len(prepared)
    nl = np.array([m.nlayer for m in prepared], dtype=np.int64)
    nlmax = int(nl.max())
    H = np.zeros((nmod, max(nlmax - 1, 1)))
    VP = np.zeros((nmod, nlmax))
    VS = np.zeros((nmod, nlmax))
    RHO = np.zeros((nmod, nlmax))
    CC = np.empty(nmod)
    BETMX = np.empty(nmod)
    BETMN = np.empty(nmod)
    for i, m in enumerate(prepared):
        n = m.nlayer
        H[i, :n - 1] = m.h
        VP[i, :n] = m.vp
        VS[i, :n] = m.vs
        RHO[i, :n] = m.rho
        BETMN[i], BETMX[i], CC[i] = _cps_start_values(m)

    old_threads = numba.get_num_threads()
    if n_threads is not None:
        numba.set_num_threads(max(1, min(int(n_threads), numba.config.NUMBA_NUM_THREADS)))
    # models differ in cost (number of layers, modes found): hand them out
    # one by one instead of in fixed blocks, so no core waits for another
    old_chunk = numba.set_parallel_chunksize(1)
    try:
        ph, gr, last, failed = dispersion_batch_kernel(
            periods, nmodes, ifunc, H, VP, VS, RHO, nl, CC, BETMX,
            dc, onea, bool(return_group), float(hfrac))
    finally:
        numba.set_parallel_chunksize(old_chunk)
        numba.set_num_threads(old_threads)

    state = [{
        "ifunc": ifunc, "iflsph": int(iflsph), "nmodes": nmodes,
        "nper": periods.size, "ddc": dc, "sone": onea, "hfrac": hfrac,
        "betmn": float(BETMN[i]), "betmx": float(BETMX[i]), "backend": "numba",
        "last_success_index": [int(v) for v in last[i]],
        "failed_from_index": [None if v < 0 else int(v) for v in failed[i]],
    } for i in range(nmod)]
    return {"periods": periods, "phase": ph,
            "group": gr if return_group else None, "state": state}


# ---------------------------
# 6) Example / smoke test
# ---------------------------

if __name__ == "__main__":
    # Example: top water layer + solids + halfspace (Rayleigh)
    h = np.array([2.0, 10.0, 20.0, 30.0])                 # 4 finite layers
    vp = np.array([1.5, 5.8, 6.5, 7.2, 8.0])              # + halfspace
    vs = np.array([0.0, 3.2, 3.7, 4.0, 4.5])              # water vs=0
    rho = np.array([1.0, 2.7, 2.9, 3.1, 3.3])

    model = LayeredModel(h=h, vp=vp, vs=vs, rho=rho)
    solver = Surf96Solver(model, iflsph=0)

    periods = np.linspace(0.5, 60.0, 50)
    out = solver.dispersion(periods, wave="rayleigh", nmodes=1, return_group=True)

    print("Phase:", out["phase"][0])
    print("Group:", out["group"][0])
    print("State:", out["state"])
