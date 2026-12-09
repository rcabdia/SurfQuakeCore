"""
surf96_numba.py

Numba-compiled kernel for surf96.Surf96Solver.

It is a line-by-line port of the pure-Python reference in surf96.py
(dltar1_love_CPS, dltar4_rayleigh_CPS with _var/_dnka/_normc, the
RootFinder getsol/_nevill logic and the mode/period loop of
Surf96Solver.dispersion), compiled as one piece so that no Python is
executed between secular-function evaluations.

Arithmetic is real float64.  In the Python reference the radicals

    ra = sqrt((wvno + xka) * |wvno - xka|),  rb = ...

are square roots of non-negative numbers, so they are always real; the
complex type there carries a zero imaginary part.  The branch on
wvno < xka (trig) / wvno > xka (hyperbolic) is what selects the wave
behaviour, exactly as in CPS.

surf96.py keeps the reference implementation; use
Surf96Solver(..., backend="python") to run it and compare.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

TWOPI = 2.0 * np.pi


@njit(cache=True)
def _sign(x):
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


# ---------------------------------------------------------------------------
# Secular functions
# ---------------------------------------------------------------------------

@njit(cache=True)
def love_secular(h, vs, rho, wvno, omega):
    """Port of dltar1_love_CPS."""
    n = vs.shape[0]
    llw = 1 if vs[0] <= 0.0 else 0

    beta1 = vs[n - 1]
    rho1 = rho[n - 1]
    if beta1 <= 0.0:
        return 1.0

    xkb = omega / beta1
    rb = math.sqrt((wvno + xkb) * abs(wvno - xkb))
    e1 = rho1 * rb
    e2 = 1.0 / (beta1 * beta1)

    for m in range(n - 2, llw - 1, -1):
        beta1 = vs[m]
        rho1 = rho[m]
        xmu = rho1 * beta1 * beta1
        xkb = omega / beta1
        rb = math.sqrt((wvno + xkb) * abs(wvno - xkb))
        q = h[m] * rb

        if wvno < xkb:
            sinq = math.sin(q)
            y = sinq / rb
            z = -rb * sinq
            cosq = math.cos(q)
        elif wvno == xkb:
            cosq = 1.0
            y = h[m]
            z = 0.0
        else:
            fac = 0.0
            if q < 16.0:
                fac = math.exp(-2.0 * q)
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

    return e1


@njit(cache=True)
def _var(p, q, ra, rb, wvno, xka, xkb, dpth):
    """Port of _var (returns the same 13 quantities)."""
    pex = 0.0
    sex = 0.0

    if wvno < xka:
        sinp = math.sin(p)
        w = sinp / ra
        x = -ra * sinp
        cosp = math.cos(p)
    elif wvno == xka:
        cosp = 1.0
        w = dpth
        x = 0.0
    else:
        pex = p
        fac = 0.0
        if p < 16.0:
            fac = math.exp(-2.0 * p)
        cosp = 0.5 * (1.0 + fac)
        sinp = 0.5 * (1.0 - fac)
        w = sinp / ra
        x = ra * sinp

    if wvno < xkb:
        sinq = math.sin(q)
        y = sinq / rb
        z = -rb * sinq
        cosq = math.cos(q)
    elif wvno == xkb:
        cosq = 1.0
        y = dpth
        z = 0.0
    else:
        sex = q
        fac = 0.0
        if q < 16.0:
            fac = math.exp(-2.0 * q)
        cosq = 0.5 * (1.0 + fac)
        sinq = 0.5 * (1.0 - fac)
        y = sinq / rb
        z = rb * sinq

    exa = pex + sex
    a0 = 0.0
    if exa < 60.0:
        a0 = math.exp(-exa)

    cpcq = cosp * cosq
    cpy = cosp * y
    cpz = cosp * z
    cqw = cosq * w
    cqx = cosq * x
    xy = x * y
    xz = x * z
    wy = w * y
    wz = w * z
    # (the reference rescales cosq, y, z by exp(sex - pex) afterwards, but
    #  does not return them, so that step has no effect on the result)
    return w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz


@njit(cache=True)
def _dnka(ca, wvno2, gam, gammk, rho, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz):
    """Port of _dnka; fills the preallocated 5x5 array ``ca``."""
    one = 1.0
    two = 2.0
    gamm1 = gam - one
    twgm1 = gam + gamm1
    gmgmk = gam * gammk
    gmgm1 = gam * gamm1
    gm1sq = gamm1 * gamm1
    rho2 = rho * rho
    a0pq = a0 - cpcq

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


@njit(cache=True)
def rayleigh_secular(h, vp, vs, rho, wvno, omega):
    """Port of dltar4_rayleigh_CPS."""
    if omega < 1e-4:
        omega = 1e-4

    n = vp.shape[0]
    llw = 1 if vs[0] <= 0.0 else 0
    wvno2 = wvno * wvno

    a_hs = vp[n - 1]
    b_hs = vs[n - 1]
    rho_hs = rho[n - 1]
    if b_hs <= 0.0:
        return 1.0

    xka = omega / a_hs
    xkb = omega / b_hs
    ra = math.sqrt((wvno + xka) * abs(wvno - xka))
    rb = math.sqrt((wvno + xkb) * abs(wvno - xkb))
    t = b_hs / omega
    gammk = 2.0 * t * t
    gam = gammk * wvno2
    gamm1 = gam - 1.0

    e = np.empty(5)
    ee = np.empty(5)
    ca = np.empty((5, 5))
    e[0] = rho_hs * rho_hs * (gamm1 * gamm1 - gam * gammk * ra * rb)
    e[1] = -rho_hs * ra
    e[2] = rho_hs * (gamm1 - gammk * ra * rb)
    e[3] = rho_hs * rb
    e[4] = wvno2 - ra * rb

    for m in range(n - 2, llw - 1, -1):
        a = vp[m]
        b = vs[m]
        rho_m = rho[m]
        dpth = h[m]

        xka = omega / a
        xkb = omega / b
        t = b / omega
        gammk = 2.0 * t * t
        gam = gammk * wvno2

        ra = math.sqrt((wvno + xka) * abs(wvno - xka))
        rb = math.sqrt((wvno + xkb) * abs(wvno - xkb))
        p = ra * dpth
        q = rb * dpth

        (w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx,
         xy, xz, wy, wz) = _var(p, q, ra, rb, wvno, xka, xkb, dpth)
        _dnka(ca, wvno2, gam, gammk, rho_m, a0, cpcq, cpy, cpz, cqw, cqx, xy, xz, wy, wz)

        t1 = 0.0
        for i in range(5):
            s = 0.0
            for j in range(5):
                s += e[j] * ca[j, i]
            ee[i] = s
            if abs(s) > t1:
                t1 = abs(s)
        if t1 < 1e-40:                       # _normc
            t1 = 1.0
        for i in range(5):
            e[i] = ee[i] / t1

    if llw == 1:                             # top water layer
        a = vp[0]
        rho_w = rho[0]
        dpth = h[0]
        xka = omega / a
        ra = math.sqrt((wvno + xka) * abs(wvno - xka))
        p = ra * dpth
        znul = 1e-5
        (w, cosp, exa, a0, cpcq, cpy, cpz, cqw, cqx,
         xy, xz, wy, wz) = _var(p, znul, ra, znul, wvno, xka, znul, dpth)
        w0 = -rho_w * w
        return cosp * e[0] + w0 * e[1]

    return e[0]


@njit(cache=True)
def secular(ifunc, h, vp, vs, rho, wvno, omega):
    """ifunc 1 = Love, 2 = Rayleigh."""
    if ifunc == 1:
        return love_secular(h, vs, rho, wvno, omega)
    return rayleigh_secular(h, vp, vs, rho, wvno, omega)


# ---------------------------------------------------------------------------
# Root finding (RootFinder._half / _nevill / getsol)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _half(omega, ifunc, h, vp, vs, rho, c1, c2):
    c3 = 0.5 * (c1 + c2)
    return c3, secular(ifunc, h, vp, vs, rho, omega / c3, omega)


@njit(cache=True)
def _nevill(t, c1, c2, del1, del2, ifunc, h, vp, vs, rho):
    omega = TWOPI / t
    c3, del3 = _half(omega, ifunc, h, vp, vs, rho, c1, c2)
    nev = 1
    nctrl = 1
    x = np.zeros(20)
    y = np.zeros(20)
    x_work = np.zeros(20)
    y_work = np.zeros(20)
    m = 1

    while True:
        nctrl += 1
        if nctrl >= 100:
            return c3

        if (c3 < min(c1, c2)) or (c3 > max(c1, c2)):
            nev = 0
            c3, del3 = _half(omega, ifunc, h, vp, vs, rho, c1, c2)

        s13 = del1 - del3
        s32 = del3 - del2

        if _sign(del3) * _sign(del1) < 0:
            c2 = c3
            del2 = del3
        else:
            c1 = c3
            del1 = del3

        if abs(c1 - c2) <= 1e-6 * abs(c1):
            return c3

        if _sign(s13) != _sign(s32):
            nev = 0

        ss1 = abs(del1)
        ss2 = abs(del2)
        s1 = 0.01 * ss1
        s2 = 0.01 * ss2

        if (s1 > ss2) or (s2 > ss1) or (nev == 0):
            c3, del3 = _half(omega, ifunc, h, vp, vs, rho, c1, c2)
            nev = 1
            m = 1
        else:
            if nev == 2:
                x[m] = c3
                y[m] = del3
            else:
                x[0] = c1
                y[0] = del1
                x[1] = c2
                y[1] = del2
                m = 1

            mm = min(m, 10)
            for i in range(20):
                x_work[i] = x[i]
                y_work[i] = y[i]
            x_work[mm] = c3
            y_work[mm] = del3

            ok = True
            for kk in range(mm):
                j = mm - kk - 1
                denom = y_work[mm] - y_work[j]
                if abs(denom) < 1e-10 * abs(y_work[mm]):
                    ok = False
                    break
                x_work[j] = (-y_work[j] * x_work[j + 1] + y_work[mm] * x_work[j]) / denom

            if not ok:
                c3, del3 = _half(omega, ifunc, h, vp, vs, rho, c1, c2)
                nev = 1
                m = 1
            else:
                c3 = x_work[0]
                del3 = secular(ifunc, h, vp, vs, rho, omega / c3, omega)
                nev = 2
                m = min(m + 1, 10)


@njit(cache=True)
def _getsol(t, c1, clow, cm, ifunc, h, vp, vs, rho, ifirst, del1st, dc, betmx):
    """Port of RootFinder.getsol.  ``del1st`` is the RootFinder state
    (NaN = not set yet).  Returns (ok, root, del1st)."""
    omega = TWOPI / t
    del1 = secular(ifunc, h, vp, vs, rho, omega / c1, omega)

    if ifirst:
        del1st = del1
    d1st = del1 if math.isnan(del1st) else del1st
    plmn = _sign(d1st) * _sign(del1)

    if ifirst:
        idir = 1
    else:
        idir = 1 if plmn >= 0 else -1

    ccur = c1
    dcur = del1

    while True:
        c2 = ccur + dc if idir > 0 else ccur - dc

        if c2 <= clow:
            idir = 1
            ccur = clow
            continue

        del2 = secular(ifunc, h, vp, vs, rho, omega / c2, omega)

        if _sign(dcur) != _sign(del2):
            cn = _nevill(t, ccur, c2, dcur, del2, ifunc, h, vp, vs, rho)
            if cn > betmx:
                return False, np.nan, del1st
            return True, cn, del1st

        ccur = c2
        dcur = del2

        if ccur < cm:
            return False, np.nan, del1st
        if ccur >= (betmx + dc):
            return False, np.nan, del1st


# ---------------------------------------------------------------------------
# Mode / period loop (Surf96Solver.dispersion)
# ---------------------------------------------------------------------------

@njit(cache=True)
def dispersion_kernel(periods, nmodes, ifunc, h, vp, vs, rho,
                      cc, dc, onea, betmx, return_group, hfrac):
    """
    Returns phase (nmodes, nper), group (nmodes, nper; NaN if not asked),
    last_success_index (nmodes,), failed_from_index (nmodes; -1 = none).
    """
    nper = periods.shape[0]
    one = 1e-2
    phase = np.full((nmodes, nper), np.nan)
    group = np.full((nmodes, nper), np.nan)
    last_ok = np.full(nmodes, -1, dtype=np.int64)
    failed = np.full(nmodes, -1, dtype=np.int64)

    for iq in range(nmodes):
        del1st = np.nan                      # new RootFinder per mode
        cm = cc
        for k in range(nper):
            t1 = periods[k]

            if k == 0 and iq == 0:
                c1 = cc
                clow = cc
                ifirst = True
            elif k == 0 and iq > 0:
                prev = phase[iq - 1, 0]
                c1 = (prev if np.isfinite(prev) else cc) + one * dc
                clow = c1
                ifirst = True
            elif k > 0 and iq > 0:
                ifirst = False
                prev_mode_here = phase[iq - 1, k]
                base = prev_mode_here if np.isfinite(prev_mode_here) else phase[iq - 1, k - 1]
                clow = base + one * dc
                c1 = phase[iq, k - 1]
                if not np.isfinite(c1):
                    c1 = clow
                if c1 < clow:
                    c1 = clow
            else:
                ifirst = False
                c1 = phase[iq, k - 1] - onea * dc
                if not np.isfinite(c1):
                    c1 = cc
                clow = cm

            ok, root, del1st = _getsol(t1, c1, clow, cm, ifunc, h, vp, vs, rho,
                                       ifirst, del1st, dc, betmx)
            if not ok:
                failed[iq] = k
                break

            phase[iq, k] = root
            last_ok[iq] = k

            if return_group:
                tA = t1 / (1.0 + hfrac)
                tB = t1 / (1.0 - hfrac)
                okA, cA, del1st = _getsol(tA, root, clow, cm, ifunc, h, vp, vs, rho,
                                          False, del1st, dc, betmx)
                okB, cB, del1st = _getsol(tB, root, clow, cm, ifunc, h, vp, vs, rho,
                                          False, del1st, dc, betmx)
                if okA and okB and np.isfinite(cA) and np.isfinite(cB):
                    denom = (1.0 / (tA * cA)) - (1.0 / (tB * cB))
                    numer = (1.0 / tA) - (1.0 / tB)
                    if denom != 0.0 and np.isfinite(denom) and np.isfinite(numer):
                        group[iq, k] = numer / denom

    return phase, group, last_ok, failed


# ---------------------------------------------------------------------------
# Many models in parallel (one model per thread, prange)
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def dispersion_batch_kernel(periods, nmodes, ifunc, H, VP, VS, RHO, NL,
                            CC, BETMX, dc, onea, return_group, hfrac):
    """
    Run dispersion_kernel for every model, models distributed over threads.

    H, VP, VS, RHO : (nmod, nlmax) padded arrays; model i uses its first
                     NL[i] layers (H: first NL[i]-1 thicknesses).
    CC, BETMX      : (nmod,) per-model start values (_cps_start_values).
    Returns PHASE, GROUP (nmod, nmodes, nper), LAST, FAILED (nmod, nmodes).
    """
    nmod = NL.shape[0]
    nper = periods.shape[0]
    PHASE = np.full((nmod, nmodes, nper), np.nan)
    GROUP = np.full((nmod, nmodes, nper), np.nan)
    LAST = np.full((nmod, nmodes), -1, dtype=np.int64)
    FAILED = np.full((nmod, nmodes), -1, dtype=np.int64)

    for i in prange(nmod):
        n = NL[i]
        ph, gr, lo, fa = dispersion_kernel(
            periods, nmodes, ifunc,
            np.ascontiguousarray(H[i, :n - 1]), np.ascontiguousarray(VP[i, :n]),
            np.ascontiguousarray(VS[i, :n]), np.ascontiguousarray(RHO[i, :n]),
            CC[i], dc, onea, BETMX[i], return_group, hfrac)
        PHASE[i] = ph
        GROUP[i] = gr
        LAST[i] = lo
        FAILED[i] = fa

    return PHASE, GROUP, LAST, FAILED
