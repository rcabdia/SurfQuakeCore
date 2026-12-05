# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: stacking.py
# Program: surfQuake & ISP
# Purpose: Moveout correction and back-azimuth / distance stacks of receiver functions
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

import numpy as np

from surfquakecore.receiver_functions.rf_utils import KM_PER_DEG


def ps_delay_curve(p_sdeg, vp=6.3, vpvs=1.73, max_depth=800.0, dz=0.1):
    """
    Ps - P delay time as a function of depth, for a homogeneous layer (vp, vp/vs).

    Returns
    -------
    depth (km), delay (s)
    """
    vs = vp / vpvs
    p = p_sdeg / KM_PER_DEG
    depth = np.arange(0.0, max_depth + dz, dz)
    eta_s = np.sqrt(max(1.0 / vs ** 2 - p ** 2, 0.0))
    eta_p = np.sqrt(max(1.0 / vp ** 2 - p ** 2, 0.0))
    return depth, depth * (eta_s - eta_p)


def moveout_correction(rf, time, p_sdeg, ref_slowness=6.4, vp=6.3, vpvs=1.73):
    """
    Ps moveout correction to a reference slowness (s/deg).

    Each sample at delay t > 0 is mapped to the depth where the Ps conversion of slowness p has that
    delay and then to the delay of the same depth at the reference slowness. Samples at t <= 0 are
    not moved. The result is resampled to the original time axis.
    """
    rf = np.asarray(rf, dtype=np.float64)
    time = np.asarray(time, dtype=np.float64)
    tmax = max(time.max(), 1.0)
    # depth needed so the delay curves cover the whole trace, with some margin
    _, d1 = ps_delay_curve(max(p_sdeg, ref_slowness), vp, vpvs, max_depth=10.0)
    rate = d1[-1] / 10.0 if d1[-1] > 0 else 0.1
    max_depth = 1.2 * tmax / rate + 10.0
    _, tps = ps_delay_curve(p_sdeg, vp, vpvs, max_depth=max_depth)
    _, tref = ps_delay_curve(ref_slowness, vp, vpvs, max_depth=max_depth)

    t_new = time.copy()
    pos = time > 0
    t_new[pos] = np.interp(time[pos], tps, tref)
    return np.interp(time, t_new, rf, left=0.0, right=0.0)


def _normalize(x):
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


def bin_centers(min_value, max_value, bin_size):
    """Centres of consecutive bins of width bin_size covering [min_value, max_value]."""
    if bin_size <= 0:
        raise ValueError("bin_size must be > 0")
    n = max(int(np.ceil((max_value - min_value) / bin_size - 1e-9)), 1)
    return min_value + bin_size * (np.arange(n) + 0.5)


def _in_bin(values, center, half_width, wrap=None):
    d = values - center
    if wrap:
        d = (d + 0.5 * wrap) % wrap - 0.5 * wrap
    return np.abs(d) <= half_width + 1e-9


def compute_stacks(records, stack_by="baz", bin_size=10.0, overlap=0.0, moveout=True,
                   ref_slowness=6.4, vp=6.3, vpvs=1.73, min_dist=30.0, max_dist=95.0,
                   component=0, normalize=True):
    """
    Stacks of accepted receiver functions.

    Parameters
    ----------
    records : list of RFRecord
    stack_by : 'baz' or 'distance'
    bin_size : float
        Bin width (deg). 0 returns every receiver function (moveout-corrected) without stacking.
    overlap : float
        Each bin is widened by ``overlap`` (deg) at both sides, so consecutive bins share data
        (as in ISP). Back-azimuth bins wrap around 360.
    moveout : bool
        Apply Ps moveout correction to ref_slowness (s/deg) before stacking.
    component : int
        Row of the receiver functions to stack (0 = main component).

    Returns
    -------
    time : array
    full_stack : array (linear stack of all accepted, NaN if none)
    stacks : list of arrays
    centers : list of float (bin centre or the value of each receiver function)
    counts : list of int
    """
    recs = [r for r in records if r.accepted]
    if not recs:
        return None, None, [], [], []
    time = recs[0].time
    traces, values = [], []
    for r in recs:
        y = np.interp(time, r.time, r.data[component], left=0.0, right=0.0)
        if moveout:
            y = moveout_correction(y, time, r.ray_param, ref_slowness, vp, vpvs)
        traces.append(y)
        values.append(r.baz if stack_by in ("baz", "back_azimuth", "back az.") else r.distance)
    traces = np.array(traces)
    values = np.array(values)
    full = traces.mean(axis=0)
    if normalize:
        full = _normalize(full)

    if not bin_size:
        order = np.argsort(values)
        stacks = [_normalize(traces[i]) if normalize else traces[i] for i in order]
        return time, full, stacks, list(values[order]), [1] * len(order)

    is_baz = stack_by in ("baz", "back_azimuth", "back az.")
    centers_all = bin_centers(0.0, 360.0, bin_size) if is_baz else bin_centers(min_dist, max_dist, bin_size)
    stacks, centers, counts = [], [], []
    for c in centers_all:
        inside = _in_bin(values, c, 0.5 * bin_size + overlap, wrap=360.0 if is_baz else None)
        n = int(inside.sum())
        if n == 0:
            continue
        s = traces[inside].mean(axis=0)
        stacks.append(_normalize(s) if normalize else s)
        centers.append(float(c))
        counts.append(n)
    return time, full, stacks, centers, counts
