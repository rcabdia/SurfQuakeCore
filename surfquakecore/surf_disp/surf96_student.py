"""
surf96_student.py

A student-friendly Python reference that mirrors the *core ideas* behind
Herrmann's CPS / SURF96 dispersion codes:

- Build a secular function F(c, ω) for layered media
- Bracket roots in phase velocity
- Refine roots (bisection used here for clarity)

Implemented:
- Love waves (SH) using a simple SH formulation (close in spirit to CPS dltar1)
- Rayleigh waves (P-SV) using the Dunkin 5×5 compound matrix formulation
  (ported conceptually from the Fortran snippets in SRFDIS/SURF96)

This is meant for teaching, not as a production tool.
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
          (vs can be 0 for a water layer at the top; SURF96 supports one liquid layer)
    rho : density for all layers incl halfspace, length N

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
        return self.vp.size


# ---------------------------
# 2) Helpers: bracketing and refinement
# ---------------------------

def bracket_root(f, c_start: float, c_end: float, dc: float) -> Optional[Tuple[float, float]]:
    """
    Scan c from c_start to c_end in steps of dc to find a sign change.
    Returns (c1, c2) or None.
    """
    c1 = float(c_start)
    f1 = float(f(c1))

    c2 = c1 + dc
    while c2 <= c_end:
        f2 = float(f(c2))
        if np.sign(f1) == 0:
            return (c1, c1)
        if np.sign(f1) != np.sign(f2):
            return (c1, c2)
        c1, f1 = c2, f2
        c2 += dc
    return None


def bisect_root(f, a: float, b: float, tol: float = 1e-6, maxiter: int = 200) -> float:
    """
    Classic bisection root finder. Requires a sign change bracket.
    """
    fa = float(f(a))
    fb = float(f(b))
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if np.sign(fa) == np.sign(fb):
        raise ValueError("No sign change in bracket")

    for _ in range(maxiter):
        m = 0.5 * (a + b)
        fm = float(f(m))
        if abs(b - a) < tol * max(1.0, abs(m)):
            return m
        if np.sign(fa) != np.sign(fm):
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b)


# ---------------------------
# 3) Love waves (SH): a simple teaching secular function
# ---------------------------

def love_secular(model: LayeredModel, T: float, c: float) -> float:
    """
    Teaching version of Love-wave secular function:
    returns a signed scalar whose zeros correspond to Love-wave modes.

    Note: Production CPS uses a very stable normalized stacking. Here we use a
    simplified variant for readability. For Rayleigh we port the compound
    matrix method more directly.
    """
    omega = 2.0 * np.pi / T
    k = omega / c

    # Find lowest solid layer index (water layer allowed at top: vs=0)
    llw = 0
    if model.vs[0] <= 0.0:
        llw = 1  # skip top water layer for SH

    # Start in halfspace (last layer)
    vs_hs = model.vs[-1]
    if vs_hs <= 0:
        return 1.0

    rho_hs = model.rho[-1]
    mu_hs = rho_hs * vs_hs**2
    q_hs = np.sqrt((omega / vs_hs) ** 2 - k**2 + 0j)

    # State vector [u, tau]^T at top of halfspace
    u = 1.0 + 0j
    tau = mu_hs * q_hs * u

    # Propagate upward through solid layers
    for i in range(model.nlayer - 2, llw - 1, -1):
        hi = model.h[i]
        vsi = model.vs[i]
        rhoi = model.rho[i]
        mui = rhoi * vsi**2
        qi = np.sqrt((omega / vsi) ** 2 - k**2 + 0j)

        qh = qi * hi
        cqh = np.cos(qh)
        sqh = np.sin(qh)

        eps = 1e-14
        if abs(qi) < eps:
            inv_mu_q_sin = hi / mui
            mu_q_sin = mui * qi * qh
        else:
            inv_mu_q_sin = (sqh / (mui * qi))
            mu_q_sin = (mui * qi) * sqh

        u_new = cqh * u + inv_mu_q_sin * tau
        tau_new = -mu_q_sin * u + cqh * tau
        u, tau = u_new, tau_new

    return float(np.real(tau))


# ---------------------------
# 4) Rayleigh waves (P–SV): Dunkin 5×5 compound matrix (teaching port)
# ---------------------------

def _var(p, q, ra, rb, wvno, xka, xkb, dpth):
    """
    Compute normalized terms and cross products for the compound matrix method.
    Returns:
      w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz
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

    qmp = sex - pex
    fac = 0.0
    if qmp > -40.0:
        fac = float(np.exp(qmp))
    cosq = cosq * fac
    y = y * fac
    z = z * fac

    return w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


def _dnka(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz):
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
    v = vec / t1
    ex = float(np.log(t1))
    return v, ex


def rayleigh_secular(model: LayeredModel, T: float, c: float) -> float:
    """
    Rayleigh-wave secular function using Dunkin 5×5 compound matrix stacking.
    Returns a signed scalar whose zeros correspond to Rayleigh-wave modes.
    """
    omega = 2.0 * np.pi / T
    if omega < 1e-4:
        omega = 1e-4

    wvno = omega / c
    wvno2 = wvno * wvno

    # Optional water layer at top:
    llw = 0
    if model.vs[0] <= 0.0:
        llw = 1

    # Halfspace
    a_hs = model.vp[-1]
    b_hs = model.vs[-1]
    rho_hs = model.rho[-1]
    if b_hs <= 0.0:
        return 1.0

    xka = omega / a_hs
    xkb = omega / b_hs
    ra = np.sqrt((wvno + xka) * np.abs(wvno - xka) + 0j)
    rb = np.sqrt((wvno + xkb) * np.abs(wvno - xkb) + 0j)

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

    # Stack finite layers upward (skip water if present)
    for m in range(model.nlayer - 2, llw - 1, -1):
        a = model.vp[m]
        b = model.vs[m]
        rho = model.rho[m]
        dpth = model.h[m]

        xka = omega / a
        xkb = omega / b
        t = b / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2

        ra = np.sqrt((wvno + xka) * np.abs(wvno - xka) + 0j)
        rb = np.sqrt((wvno + xkb) * np.abs(wvno - xkb) + 0j)
        p = ra * dpth
        q = rb * dpth

        w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = _var(
            p, q, ra, rb, wvno, xka, xkb, dpth
        )
        ca = _dnka(wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz)

        ee = np.zeros(5, dtype=complex)
        for i in range(5):
            ee[i] = np.dot(e, ca[:, i])

        ee, _ = _normc(ee)
        e = ee

    # Water layer contribution if present
    if llw == 1:
        a = model.vp[0]
        rho = model.rho[0]
        dpth = model.h[0]

        xka = omega / a
        ra = np.sqrt((wvno + xka) * np.abs(wvno - xka) + 0j)
        p = ra * dpth

        znul = 1e-5
        w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz = _var(
            p, znul, ra, znul, wvno, xka, znul, dpth
        )
        w0 = -rho * w
        val = cosp * e[0] + w0 * e[1]
        return float(np.real(val))

    return float(np.real(e[0]))


# ---------------------------
# 5) Dispersion curve routines
# ---------------------------

def dispersion_curve_with_group(
    model: LayeredModel,
    periods: np.ndarray,
    wave: str = "rayleigh",
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
    dc: float = 0.01,
    tol: float = 1e-6,
    return_group: bool = False,
    hfrac: float = 0.005,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict]:
    """
    Compute dispersion curves consistent with the CPS/SURF96 approach.

    Parameters
    ----------
    model : LayeredModel
        1-D layered model. A single *top* water layer is supported:
        set vs[0] <= 0 (e.g., 0.0) and vp[0] = water P velocity (e.g., 1.5 km/s).
        Love waves ignore the water layer (CPS behavior). Rayleigh waves include it.
    periods : array
        Periods (s).
    wave : {"love","rayleigh"}
        Wave type.
    cmin, cmax : float
        Phase velocity search bounds (km/s). If omitted, inferred from solid Vs values.
    dc : float
        Phase velocity step for bracketing (km/s).
    tol : float
        Relative tolerance for bisection refinement.
    return_group : bool
        If True, also compute group velocity using the CPS finite-difference formula.
    hfrac : float
        Fractional perturbation used by CPS (typically 0.005).

        SURF96 uses two perturbed periods:
          T_a = T/(1+h),  T_b = T/(1-h)

        Solve for phase velocities at T_a and T_b and compute:
          U = (1/T_a - 1/T_b) / (1/(T_a*c_a) - 1/(T_b*c_b))

    Returns
    -------
    c_phase : ndarray
        Phase velocities at requested periods (km/s), NaN where not found.
    c_group : ndarray or None
        Group velocities at requested periods (km/s), NaN where not found.
        None if return_group is False.
    info : dict
        Diagnostics including failure indices and brackets.

    Notes
    -----
    - This teaching implementation finds ONE root per period (often the fundamental)
      because we scan for the first sign change in the chosen [cmin, cmax] range.
      Higher modes require scanning for subsequent sign changes.
    - Group velocity is more sensitive than phase velocity; it may fail even if phase succeeds.
    """
    periods = np.asarray(periods, dtype=float)

    # Default bounds from SOLID layers only (vs>0)
    vs_solids = model.vs[model.vs > 0.0]
    if vs_solids.size == 0:
        raise ValueError("No solid layers (vs>0) found")

    if cmin is None:
        cmin = 0.7 * float(np.min(vs_solids))
    if cmax is None:
        cmax = 0.999 * float(np.max(vs_solids))

    if wave.lower().startswith("lov"):
        secular = lambda T, cc: love_secular(model, T, cc)
    elif wave.lower().startswith("ray"):
        secular = lambda T, cc: rayleigh_secular(model, T, cc)
    else:
        raise ValueError("wave must be 'love' or 'rayleigh'")

    # --- Phase velocities at requested periods
    c_phase = np.full(periods.shape, np.nan, dtype=float)
    failed_phase: List[int] = []
    brackets_phase: List[Optional[Tuple[float, float]]] = []

    for i, T in enumerate(periods):
        f = lambda cc: secular(float(T), float(cc))
        br = bracket_root(f, cmin, cmax, dc)
        brackets_phase.append(br)
        if br is None:
            failed_phase.append(i)
            continue
        a, b = br
        try:
            c_phase[i] = bisect_root(f, a, b, tol=tol)
        except Exception:
            failed_phase.append(i)

    c_group = None
    failed_group: List[int] = []
    group_details = None

    if return_group:
        c_group = np.full(periods.shape, np.nan, dtype=float)

        Ta = periods / (1.0 + hfrac)
        Tb = periods / (1.0 - hfrac)

        ca = np.full(periods.shape, np.nan, dtype=float)
        cb = np.full(periods.shape, np.nan, dtype=float)

        brackets_a: List[Optional[Tuple[float, float]]] = []
        brackets_b: List[Optional[Tuple[float, float]]] = []

        for i, (t_a, t_b) in enumerate(zip(Ta, Tb)):
            if not np.isfinite(c_phase[i]):
                failed_group.append(i)
                brackets_a.append(None)
                brackets_b.append(None)
                continue

            # Solve at Ta
            fa = lambda cc: secular(float(t_a), float(cc))
            br_a = bracket_root(fa, cmin, cmax, dc)
            brackets_a.append(br_a)
            if br_a is None:
                failed_group.append(i)
                brackets_b.append(None)
                continue
            try:
                ca[i] = bisect_root(fa, br_a[0], br_a[1], tol=tol)
            except Exception:
                failed_group.append(i)
                brackets_b.append(None)
                continue

            # Solve at Tb
            fb = lambda cc: secular(float(t_b), float(cc))
            br_b = bracket_root(fb, cmin, cmax, dc)
            brackets_b.append(br_b)
            if br_b is None:
                failed_group.append(i)
                continue
            try:
                cb[i] = bisect_root(fb, br_b[0], br_b[1], tol=tol)
            except Exception:
                failed_group.append(i)
                continue

            denom = (1.0 / (t_a * ca[i])) - (1.0 / (t_b * cb[i]))
            numer = (1.0 / t_a) - (1.0 / t_b)

            if denom == 0.0 or not np.isfinite(denom) or not np.isfinite(numer):
                failed_group.append(i)
                continue
            c_group[i] = numer / denom

        group_details = {
            "hfrac": float(hfrac),
            "Ta": Ta,
            "Tb": Tb,
            "phase_at_Ta": ca,
            "phase_at_Tb": cb,
            "brackets_Ta": brackets_a,
            "brackets_Tb": brackets_b,
        }

    info = {
        "wave": wave,
        "cmin": float(cmin),
        "cmax": float(cmax),
        "dc": float(dc),
        "tol": float(tol),
        "water_layer_supported": True,  # top fluid only; Love ignores, Rayleigh includes
        "failed_phase_indices": sorted(set(failed_phase)),
        "n_failed_phase": int(len(set(failed_phase))),
        "n_total": int(periods.size),
        "brackets_phase": brackets_phase,
        "return_group": bool(return_group),
        "failed_group_indices": sorted(set(failed_group)) if return_group else None,
        "n_failed_group": int(len(set(failed_group))) if return_group else None,
        "group": group_details,
    }

    return c_phase, c_group, info


# Backward-compatible wrapper (phase only)
def dispersion_curve(
    model: LayeredModel,
    periods: np.ndarray,
    wave: str = "rayleigh",
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
    dc: float = 0.01,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, Dict]:
    c_phase, _, info = dispersion_curve_with_group(
        model=model,
        periods=periods,
        wave=wave,
        cmin=cmin,
        cmax=cmax,
        dc=dc,
        tol=tol,
        return_group=False,
    )
    return c_phase, info


if __name__ == "__main__":

    # Example 3-layer model over halfspace
    h = np.array([1.0, 10.0, 20.0, 30.0])          # km (3 finite layers)
    vp = np.array([1.5, 5.8, 6.5, 7.2, 8.0])       # km/s (4 layers incl halfspace)
    vs = np.array([0.0, 3.2, 3.7, 4.0, 4.5])       # km/s
    rho = np.array([1.0, 2.7, 2.9, 3.1, 3.3])      # density

    model = LayeredModel(h=h, vp=vp, vs=vs, rho=rho)
    periods = np.linspace(5.0, 60.0, 12)

    cph, cgr, info = dispersion_curve_with_group(
        model, periods,
        wave="rayleigh",
        dc=0.01, return_group=True, hfrac=0.005)

    cL, infoL = dispersion_curve(model, periods, wave="love", dc=0.01)

    print("Periods:", periods)
    print("Rayleigh phase velocities:", cph)
    print("Love phase velocities:", cL)
