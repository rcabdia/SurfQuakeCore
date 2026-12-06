# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: ccp.py
# Program: surfQuake & ISP
# Purpose: Common conversion point (CCP) stacking of P receiver functions and cross-sections (rf_ccp)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

"""
Each accepted receiver function is mapped to depth along its Ps ray in a 1D model: for every depth
step the Ps-P delay and the horizontal offset of the converted S leg are accumulated, the amplitude
at that delay is taken and spread over the grid nodes inside the Fresnel zone around the conversion
point (mean or Gaussian-weighted mean).

Output (HDF5):
    stack (nz, ny, nx), hits (nz, ny, nx), lon (nx), lat (ny), depth (nz)
    attrs: settings (JSON)
Depth is positive down, relative to sea level.
"""

import json
import os

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from surfquakecore.receiver_functions.rf_utils import KM_PER_DEG, read_rf_file, velocity_profile

DEFAULT_CCP_CONFIG = {
    "input_file": "/path/to/output/rfs.h5",
    "output_file": "/path/to/output/ccp/ccp_stack.h5",
    "stations": [],
    "earth_model": "iasp91",
    "region": None,
    "margin_deg": 0.5,
    "dlon": 0.05,
    "dlat": 0.05,
    "dz": 1.0,
    "max_depth": 100.0,
    "stacking": "weighted mean",
    "fresnel_period": 1.0,
    "min_hits": 1,
    "profiles": [
        {"name": "A", "start": [-4.0, 37.0], "end": [-3.0, 37.5], "npts": 200}
    ],
    "depth_slices": [],
    "plot": True,
}


def ray_trace_ps(p_sdeg, depth, vp, vs):
    """
    Ps-P delay (s) and horizontal distance (km) of the converted S leg, for each depth.

    depth must start at the station level (0 offset) with a constant step.
    """
    p = p_sdeg / KM_PER_DEG
    dz = np.diff(depth, prepend=depth[0])
    qs = np.sqrt(np.maximum(1.0 / vs ** 2 - p ** 2, 1e-12))
    qp = np.sqrt(np.maximum(1.0 / vp ** 2 - p ** 2, 1e-12))
    tps = np.cumsum((qs - qp) * dz)
    dist = np.cumsum(p / qs * dz)
    return tps, dist


def destination(lat, lon, azimuth_deg, dist_km):
    """Point at dist_km along azimuth from (lat, lon) on a sphere (vectorised in dist_km)."""
    R = 6371.0
    lat1, lon1, az = np.radians(lat), np.radians(lon), np.radians(azimuth_deg)
    d = np.asarray(dist_km) / R
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(az))
    lon2 = lon1 + np.arctan2(np.sin(az) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 540.0) % 360.0 - 180.0


def great_circle_points(start, end, npts):
    """
    npts points on the great circle between start and end ([lon, lat]).

    Returns lons, lats, distance along the profile (km).
    """
    lon1, lat1 = np.radians(start)
    lon2, lat2 = np.radians(end)
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    f = np.linspace(0.0, 1.0, int(npts))
    if c == 0:
        return np.full(npts, start[0]), np.full(npts, start[1]), np.zeros(npts)
    A = np.sin((1 - f) * c) / np.sin(c)
    B = np.sin(f * c) / np.sin(c)
    x = A * np.cos(lat1) * np.cos(lon1) + B * np.cos(lat2) * np.cos(lon2)
    y = A * np.cos(lat1) * np.sin(lon1) + B * np.cos(lat2) * np.sin(lon2)
    z = A * np.sin(lat1) + B * np.sin(lat2)
    lats = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
    lons = np.degrees(np.arctan2(y, x))
    return lons, lats, f * c * 6371.0


def ccp_stack(stations, lon, lat, depth, model="iasp91", stacking="weighted mean", fresnel_period=1.0,
              verbose=True):
    """
    CCP stack of the accepted receiver functions.

    Parameters
    ----------
    stations : dict from read_rf_file
    lon, lat : 1D grid axes (deg); depth : 1D axis (km below sea level, constant step)
    model : earth model for the velocities (TauP name, shipped model or .tvel/.nd file)
    stacking : 'mean' or 'weighted mean'
    fresnel_period : period T (s) of the Fresnel-zone radius r = sqrt(z * vs * T) around each
        conversion point (z below the station). 'weighted mean' uses Gaussian weights with sigma = r/2.

    Returns
    -------
    stack (nz, ny, nx), hits (nz, ny, nx)
    """
    nz, ny, nx = len(depth), len(lat), len(lon)
    num = np.zeros((nz, ny, nx))
    wsum = np.zeros((nz, ny, nx))
    hits = np.zeros((nz, ny, nx))
    dz = float(depth[1] - depth[0]) if nz > 1 else 1.0
    zmax = float(depth[-1])

    m_depth, m_vp, m_vs = velocity_profile(model, max_depth=zmax + 200.0)
    lon2d, lat2d = np.meshgrid(lon, lat)
    dlon = abs(lon[1] - lon[0]) if nx > 1 else 1.0
    dlat = abs(lat[1] - lat[0]) if ny > 1 else 1.0
    weighted = str(stacking).lower().startswith("weighted")

    for sta, entry in stations.items():
        recs = [r for r in entry["rfs"] if r.accepted]
        if not recs:
            continue
        stel_km = entry["stel"] / 1000.0
        # depth samples below the station: from -elevation down
        iz0 = int(np.searchsorted(depth, -stel_km - 1e-9))
        z_grid = depth[iz0:]
        if len(z_grid) == 0:
            continue
        z_local = z_grid + stel_km                  # depth below the surface at the station
        z_model = np.maximum(z_grid, 0.0)           # depth in the model (sea level = 0)
        vp = np.interp(z_model, m_depth, m_vp)
        vs = np.interp(z_model, m_depth, m_vs)
        # Fresnel radius (km) as in ISP / Rfun (Yilmaz): r = sqrt(z * vs * T)
        r_f = np.sqrt(np.maximum(z_local, dz) * vs * fresnel_period)

        for r in recs:
            # cumulative delay/offset from the station level
            z_rel = np.concatenate([[0.0], z_local])
            vp_rel = np.concatenate([[vp[0]], vp])
            vs_rel = np.concatenate([[vs[0]], vs])
            tps, dist = ray_trace_ps(r.ray_param, z_rel, vp_rel, vs_rel)
            tps, dist = tps[1:], dist[1:]
            amp = np.interp(tps, r.time, r.rf, left=np.nan, right=np.nan)
            plat, plon = destination(entry["stla"], entry["stlo"], r.baz, dist)

            for j in range(len(z_grid)):
                a = amp[j]
                if not np.isfinite(a):
                    break
                rad_km = r_f[j]
                cos_lat = np.cos(np.radians(plat[j]))
                # index window that can be inside the radius
                ilat = np.searchsorted(lat, [plat[j] - rad_km / KM_PER_DEG - dlat, plat[j] + rad_km / KM_PER_DEG + dlat])
                ilon = np.searchsorted(lon, [plon[j] - rad_km / (KM_PER_DEG * max(cos_lat, 1e-3)) - dlon,
                                             plon[j] + rad_km / (KM_PER_DEG * max(cos_lat, 1e-3)) + dlon])
                if ilat[0] >= ilat[1] or ilon[0] >= ilon[1]:
                    continue
                sl = (slice(ilat[0], ilat[1]), slice(ilon[0], ilon[1]))
                dx = (lon2d[sl] - plon[j]) * KM_PER_DEG * cos_lat
                dy = (lat2d[sl] - plat[j]) * KM_PER_DEG
                d2 = dx ** 2 + dy ** 2
                inside = d2 <= rad_km ** 2
                if not np.any(inside):
                    continue
                if weighted:
                    sigma = rad_km / 2.0
                    w = np.exp(-d2 / (2 * sigma ** 2)) * inside
                else:
                    w = inside.astype(np.float64)
                k = iz0 + j
                num[k][sl] += a * w
                wsum[k][sl] += w
                hits[k][sl] += inside
        if verbose:
            print(f"   {sta}: {len(recs)} receiver functions mapped")

    stack = np.full_like(num, np.nan)
    np.divide(num, wsum, out=stack, where=wsum > 0)
    return stack, hits


def sample_profile(stack, lon, lat, depth, start, end, npts=200):
    """Vertical section of the CCP volume along the great circle start -> end ([lon, lat])."""
    lons, lats, dist = great_circle_points(start, end, npts)
    interp = RegularGridInterpolator((depth, lat, lon), stack, bounds_error=False, fill_value=np.nan)
    zz, _ = np.meshgrid(depth, dist, indexing="ij")
    pts = np.column_stack([zz.ravel(), np.tile(lats, len(depth)), np.tile(lons, len(depth))])
    section = interp(pts).reshape(len(depth), len(dist))
    return dist, section, lons, lats


def default_region(stations, margin):
    lons = [e["stlo"] for e in stations.values()]
    lats = [e["stla"] for e in stations.values()]
    return [min(lons) - margin, max(lons) + margin, min(lats) - margin, max(lats) + margin]


def write_ccp(path, stack, hits, lon, lat, depth, cfg):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("stack", data=stack.astype(np.float32), compression="gzip")
        h5.create_dataset("hits", data=hits.astype(np.float32), compression="gzip")
        h5.create_dataset("lon", data=lon)
        h5.create_dataset("lat", data=lat)
        h5.create_dataset("depth", data=depth)
        h5.attrs["settings"] = json.dumps(cfg, default=str)


def read_ccp(path):
    with h5py.File(path, "r") as h5:
        return {k: h5[k][()] for k in ("stack", "hits", "lon", "lat", "depth")}


class CCPRunner:

    def __init__(self, cfg):
        self.cfg = {**DEFAULT_CCP_CONFIG, **cfg}

    def run(self, plot_only=False):
        cfg = self.cfg
        out = os.path.abspath(os.path.expanduser(cfg["output_file"]))
        info, stations = read_rf_file(os.path.expanduser(cfg["input_file"]), stations=cfg.get("stations"))
        if info.get("phase", "P") != "P":
            raise ValueError("CCP stacking needs P receiver functions")

        if not plot_only:
            region = cfg.get("region") or default_region(stations, cfg.get("margin_deg", 0.5))
            lon = np.arange(region[0], region[1] + 1e-9, cfg["dlon"])
            lat = np.arange(region[2], region[3] + 1e-9, cfg["dlat"])
            max_elev = max(e["stel"] for e in stations.values()) / 1000.0
            z0 = -np.ceil(max(max_elev, 0.0) / cfg["dz"]) * cfg["dz"]
            depth = np.arange(z0, cfg["max_depth"] + 1e-9, cfg["dz"])
            print(f"[INFO] CCP grid: lon {region[0]:.2f}..{region[1]:.2f} ({len(lon)}), "
                  f"lat {region[2]:.2f}..{region[3]:.2f} ({len(lat)}), depth {depth[0]:.1f}..{depth[-1]:.1f} km "
                  f"({len(depth)}), model {cfg['earth_model']}")
            stack, hits = ccp_stack(stations, lon, lat, depth, model=cfg["earth_model"],
                                    stacking=cfg["stacking"], fresnel_period=cfg["fresnel_period"])
            min_hits = cfg.get("min_hits", 1)
            if min_hits and min_hits > 1:
                stack[hits < min_hits] = np.nan
            write_ccp(out, stack, hits, lon, lat, depth, cfg)
            print(f"[INFO] CCP volume written to {out}")
        elif not os.path.isfile(out):
            raise FileNotFoundError(f"{out} does not exist; run without --plot_only first")

        if cfg.get("plot", True):
            from surfquakecore.receiver_functions.rf_plot import plot_ccp_profile, plot_ccp_slice
            vol = read_ccp(out)
            fig_dir = os.path.join(os.path.dirname(out), "ccp_figures")
            os.makedirs(fig_dir, exist_ok=True)
            for i, prof in enumerate(cfg.get("profiles") or []):
                name = prof.get("name", f"P{i + 1}")
                dist, section, plons, plats = sample_profile(vol["stack"], vol["lon"], vol["lat"], vol["depth"],
                                                             prof["start"], prof["end"], prof.get("npts", 200))
                if not np.any(np.isfinite(section)):
                    print(f"[WARN] Profile {name} {prof['start']} -> {prof['end']} does not cross the CCP volume "
                          f"(lon {vol['lon'].min():.2f}..{vol['lon'].max():.2f}, "
                          f"lat {vol['lat'].min():.2f}..{vol['lat'].max():.2f}): check start/end ([lon, lat])")
                np.savez(os.path.join(fig_dir, f"ccp_profile_{name}.npz"), distance=dist, depth=vol["depth"],
                         section=section, lon=plons, lat=plats, start=prof["start"], end=prof["end"])
                plot_ccp_profile(dist, vol["depth"], section, name, prof["start"], prof["end"],
                                 os.path.join(fig_dir, f"ccp_profile_{name}.png"),
                                 stations=stations, plons=plons, plats=plats)
            for z in cfg.get("depth_slices") or []:
                plot_ccp_slice(vol, float(z), os.path.join(fig_dir, f"ccp_depth_{float(z):g}km.png"),
                               stations=stations)
            print(f"[INFO] CCP figures in {fig_dir}")
        return out
