# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: hk.py
# Program: surfQuake & ISP
# Purpose: H-k stacking of receiver functions (Zhu & Kanamori, 2000; semblance weighting after
#          Eaton et al., 2006) and its uncertainty (rf_hk)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

import csv
import os

import numpy as np
from scipy import ndimage

from surfquakecore.receiver_functions.rf_utils import KM_PER_DEG, read_rf_file

DEFAULT_HK_CONFIG = {
    "input_file": "/path/to/output/rfs.h5",
    "output_dir": "/path/to/output/hk",
    "stations": [],
    "vp": 6.3,
    "H_range": [20.0, 60.0],
    "k_range": [1.60, 1.90],
    "H_points": 200,
    "k_points": 200,
    "weights": [0.5, 0.25, 0.25],
    "semblance_weighting": True,
    "n_bootstrap": 200,
    "min_rfs": 3,
    "plot": True,
    "map": True,
}


def theoretical_times(H, k, p_sdeg, vp=6.3):
    """Delays (s) after P of Ps, PpPs and PpSs+PsPs for a layer of thickness H (km) and Vp/Vs k."""
    p = p_sdeg / KM_PER_DEG
    vs = vp / k
    eta_s = np.sqrt(1.0 / vs ** 2 - p ** 2)
    eta_p = np.sqrt(1.0 / vp ** 2 - p ** 2)
    return H * (eta_s - eta_p), H * (eta_s + eta_p), 2.0 * H * eta_s


def _phase_amplitudes(records, H_arr, k_arr, vp):
    """Amplitudes (n_rf, 3, nk, nH) of each receiver function at the Ps, PpPs, PpSs+PsPs times."""
    out = np.zeros((len(records), 3, len(k_arr), len(H_arr)), dtype=np.float32)
    for i, r in enumerate(records):
        p = r.ray_param / KM_PER_DEG
        eta_s = np.sqrt(np.maximum((k_arr / vp) ** 2 - p ** 2, 0.0))[:, None]
        eta_p = np.sqrt(max(1.0 / vp ** 2 - p ** 2, 0.0))
        t1 = H_arr[None, :] * (eta_s - eta_p)
        t2 = H_arr[None, :] * (eta_s + eta_p)
        t3 = H_arr[None, :] * 2.0 * eta_s
        time, rf = r.time, r.rf
        for j, t in enumerate((t1, t2, t3)):
            out[i, j] = np.interp(t, time, rf, left=0.0, right=0.0)
    return out


def _hk_surface(sum_a, sum_a2, n, weights, semblance):
    """Stack surface from the sums of amplitudes (3, nk, nH) and of squared amplitudes."""
    w = np.asarray(weights, dtype=np.float64)
    signs = np.array([1.0, 1.0, -1.0])  # PpSs+PsPs has negative polarity
    mean_a = sum_a / n
    if semblance:
        with np.errstate(invalid="ignore", divide="ignore"):
            sem = np.where(sum_a2 > 0, sum_a ** 2 / (n * sum_a2), 0.0)
    else:
        sem = np.ones_like(sum_a)
    return np.sum((w * signs)[:, None, None] * sem * mean_a, axis=0)


def _argmax2d(m):
    iy, ix = np.unravel_index(np.nanargmax(m), m.shape)
    return iy, ix


def error_region(matrix, H_arr, k_arr, n):
    """
    ISP / Rfun uncertainty: region around the maximum above max - std(matrix)/sqrt(N).

    Returns
    -------
    (H_min, H_max), (k_min, k_max), level, mask
    """
    level = np.sqrt(np.nanstd(matrix) ** 2 / max(n, 1))
    mask = matrix >= np.nanmax(matrix) - level
    labels, _ = ndimage.label(mask)
    iy, ix = _argmax2d(matrix)
    region = labels == labels[iy, ix]
    ks = k_arr[np.any(region, axis=1)]
    Hs = H_arr[np.any(region, axis=0)]
    return (float(Hs.min()), float(Hs.max())), (float(ks.min()), float(ks.max())), float(level), region


def hk_stack(records, vp=6.3, H_range=(20, 60), k_range=(1.6, 1.9), H_points=200, k_points=200,
             weights=(0.5, 0.25, 0.25), semblance_weighting=True, n_bootstrap=0, seed=0):
    """
    H-k stack of the accepted receiver functions of one station.

    Returns
    -------
    dict with H_arr, k_arr, matrix (nk, nH), H, k, n, H_range95, k_range95 (error region),
    H_std, k_std (bootstrap, NaN if n_bootstrap = 0)
    """
    recs = [r for r in records if r.accepted]
    n = len(recs)
    if n == 0:
        raise ValueError("no accepted receiver functions")
    H_arr = np.linspace(min(H_range), max(H_range), int(H_points))
    k_arr = np.linspace(min(k_range), max(k_range), int(k_points))
    amps = _phase_amplitudes(recs, H_arr, k_arr, vp)
    matrix = _hk_surface(amps.sum(axis=0, dtype=np.float64), (amps.astype(np.float64) ** 2).sum(axis=0),
                         n, weights, semblance_weighting)
    iy, ix = _argmax2d(matrix)
    H, k = float(H_arr[ix]), float(k_arr[iy])
    (h1, h2), (k1, k2), level, region = error_region(matrix, H_arr, k_arr, n)

    H_std = k_std = np.nan
    H_boot, k_boot = [], []
    if n_bootstrap and n > 1:
        rng = np.random.default_rng(seed)
        flat = amps.reshape(n, -1).astype(np.float64)
        flat2 = flat ** 2
        for _ in range(int(n_bootstrap)):
            counts = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
            m = _hk_surface((counts @ flat).reshape(amps.shape[1:]), (counts @ flat2).reshape(amps.shape[1:]),
                            n, weights, semblance_weighting)
            by, bx = _argmax2d(m)
            H_boot.append(H_arr[bx])
            k_boot.append(k_arr[by])
        H_std, k_std = float(np.std(H_boot)), float(np.std(k_boot))

    return {"H_arr": H_arr, "k_arr": k_arr, "matrix": matrix, "H": H, "k": k, "n": n,
            "H_range95": (h1, h2), "k_range95": (k1, k2), "error_level": level, "error_mask": region,
            "H_std": H_std, "k_std": k_std, "H_boot": np.array(H_boot), "k_boot": np.array(k_boot),
            "vp": vp}


def read_hk_results(path):
    """{'NET.STA': {'H', 'k', 'loc': [lon, lat], ...}} from hk_results.csv (as ISP read_hk_results_file)."""
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["station"]] = {"H": float(row["H"]), "k": float(row["k"]),
                                   "loc": [float(row["lon"]), float(row["lat"])],
                                   "H_std": float(row.get("H_std", "nan")),
                                   "k_std": float(row.get("k_std", "nan")), "n_rfs": int(row["n_rfs"])}
    return out


class HKRunner:

    def __init__(self, cfg):
        self.cfg = {**DEFAULT_HK_CONFIG, **cfg}

    def run(self):
        cfg = self.cfg
        out_dir = os.path.abspath(os.path.expanduser(cfg["output_dir"]))
        os.makedirs(out_dir, exist_ok=True)
        info, stations = read_rf_file(os.path.expanduser(cfg["input_file"]), stations=cfg.get("stations"))
        if info.get("phase", "P") != "P":
            raise ValueError("H-k stacking needs P receiver functions")

        rows = []
        results = {}
        for sta, entry in stations.items():
            recs = [r for r in entry["rfs"] if r.accepted]
            if len(recs) < int(cfg.get("min_rfs", 1)):
                print(f"   {sta}: {len(recs)} accepted receiver functions < min_rfs, skipped")
                continue
            res = hk_stack(recs, vp=cfg["vp"], H_range=cfg["H_range"], k_range=cfg["k_range"],
                           H_points=cfg["H_points"], k_points=cfg["k_points"], weights=cfg["weights"],
                           semblance_weighting=cfg["semblance_weighting"], n_bootstrap=cfg["n_bootstrap"])
            results[sta] = res
            print(f"   {sta}: H = {res['H']:.1f} km (+/- {res['H_std']:.1f})  Vp/Vs = {res['k']:.3f} "
                  f"(+/- {res['k_std']:.3f})  from {res['n']} RFs")
            rows.append({"station": sta, "lon": entry["stlo"], "lat": entry["stla"], "n_rfs": res["n"],
                         "H": round(res["H"], 3), "H_min": round(res["H_range95"][0], 3),
                         "H_max": round(res["H_range95"][1], 3), "k": round(res["k"], 4),
                         "k_min": round(res["k_range95"][0], 4), "k_max": round(res["k_range95"][1], 4),
                         "H_std": round(res["H_std"], 3), "k_std": round(res["k_std"], 4), "vp": cfg["vp"]})
            np.savez(os.path.join(out_dir, f"hk_{sta}.npz"), H_arr=res["H_arr"], k_arr=res["k_arr"],
                     matrix=res["matrix"], H=res["H"], k=res["k"], n=res["n"],
                     H_boot=res["H_boot"], k_boot=res["k_boot"])
            if cfg.get("plot", True):
                from surfquakecore.receiver_functions.rf_plot import plot_hk
                plot_hk(sta, entry["rfs"], res, os.path.join(out_dir, f"hk_{sta}.png"))

        csv_path = os.path.join(out_dir, "hk_results.csv")
        fields = ["station", "lon", "lat", "n_rfs", "H", "H_min", "H_max", "k", "k_min", "k_max",
                  "H_std", "k_std", "vp"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[INFO] H-k results of {len(rows)} stations written to {csv_path}")

        if cfg.get("map", True) and rows:
            from surfquakecore.receiver_functions.rf_plot import plot_hk_map
            plot_hk_map(csv_path, os.path.join(out_dir, "hk_map.png"))
        return csv_path
