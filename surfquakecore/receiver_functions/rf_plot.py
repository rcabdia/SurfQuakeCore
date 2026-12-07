# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: rf_plot.py
# Program: surfQuake & ISP
# Purpose: Figures of the receiver-function module (record sections, stacks, H-k, maps, CCP)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

import os

import matplotlib

if os.environ.get("DISPLAY", "") == "" and os.name != "nt" and matplotlib.get_backend().lower() not in ("agg",):
    try:
        matplotlib.use("Agg")
    except Exception:
        pass
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from surfquakecore.receiver_functions.rf_utils import read_rf_file
from surfquakecore.receiver_functions.stacking import compute_stacks

POS_COLOR = "#0000FF"
NEG_COLOR = "#FF0000"
REJ_COLOR = "0.6"

DEFAULT_PLOT_CONFIG = {
    "input_file": "/path/to/output/rfs.h5",
    "output_dir": "/path/to/output/rf_figures",
    "stations": [],
    "sort_by": "baz",
    "bin_size": 10.0,
    "overlap": 0.0,
    "moveout": True,
    "ref_slowness": 6.4,
    "vp": 6.3,
    "vpvs": 1.73,
    "tmin": -5.0,
    "tmax": 30.0,
    "show_rejected": True,
    "scale": 1.0,
    "format": "png",
    "show": False,
}


def _wiggle(ax, time, y, offset, scale=1.0, accepted=True, lw=0.5):
    y = y * scale
    if accepted:
        ax.plot(time, offset + y, color="k", lw=lw)
        ax.fill_between(time, offset, offset + y, where=y > 0, color=POS_COLOR, lw=0, interpolate=True)
        ax.fill_between(time, offset, offset + y, where=y < 0, color=NEG_COLOR, lw=0, interpolate=True)
    else:
        ax.plot(time, offset + y, color=REJ_COLOR, lw=lw)


def _normalize(y):
    m = np.max(np.abs(y))
    return y / m if m > 0 else y


def _finish(fig, path, show=False):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ #
# Record sections                                                      #
# ------------------------------------------------------------------ #

def plot_station(sta, entry, path, components, sort_by="baz", bin_size=10.0, overlap=0.0, moveout=True,
                 ref_slowness=6.4, vp=6.3, vpvs=1.73, tmin=-5.0, tmax=30.0, show_rejected=True,
                 scale=1.0, show=False):
    """
    One figure per station: section of every receiver function (main component and, if present,
    transverse), plus binned stacks of the accepted ones.
    """
    recs = list(entry["rfs"])
    if not show_rejected:
        recs = [r for r in recs if r.accepted]
    if not recs:
        return None
    key = (lambda r: r.baz) if sort_by == "baz" else (lambda r: r.distance)
    recs.sort(key=key)
    n_acc = sum(r.accepted for r in recs)
    comp_rows = list(range(min(len(components), 2)))
    ncols = len(comp_rows) + 1
    height = max(4.0, min(0.12 * len(recs) + 2.0, 30.0))
    fig, axes = plt.subplots(1, ncols, figsize=(4.0 * ncols, height), sharey=False,
                             gridspec_kw={"width_ratios": [1] * len(comp_rows) + [1]})
    axes = np.atleast_1d(axes)
    label = "Back-azimuth (deg)" if sort_by == "baz" else "Distance (deg)"

    for col, row in enumerate(comp_rows):
        ax = axes[col]
        for i, r in enumerate(recs):
            # every component is scaled by the maximum of the main one, so T is comparable to R
            ref = np.max(np.abs(r.data[0]))
            y = r.data[row] / ref if ref > 0 else r.data[row]
            _wiggle(ax, r.time, 0.5 * scale * y, i, accepted=r.accepted)
        ax.set_xlim(tmin, tmax)
        ax.set_ylim(-1, len(recs))
        ticks = np.arange(0, len(recs), max(1, len(recs) // 15))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{key(recs[i]):.0f}" for i in ticks], fontsize=7)
        ax.axvline(0, color="0.5", lw=0.5, ls="--")
        ax.set_xlabel("Time after P (s)")
        ax.set_title(f"{components[row]}  ({n_acc}/{len(recs)} accepted)", fontsize=9)
        if col == 0:
            ax.set_ylabel(label)

    ax = axes[-1]
    stack_by = "baz" if sort_by == "baz" else "distance"
    time, full, stacks, centers, counts = compute_stacks(
        entry["rfs"], stack_by=stack_by, bin_size=bin_size, overlap=overlap, moveout=moveout,
        ref_slowness=ref_slowness, vp=vp, vpvs=vpvs)
    if time is not None:
        for i, (s, c, n) in enumerate(zip(stacks, centers, counts)):
            _wiggle(ax, time, 0.5 * scale * s, i)
        _wiggle(ax, time, 0.8 * scale * full, len(stacks) + 0.8)
        ax.set_yticks(list(range(len(stacks))) + [len(stacks) + 0.8])
        ax.set_yticklabels([f"{c:.0f} ({n})" for c, n in zip(centers, counts)] + ["all"], fontsize=7)
        ax.set_ylim(-1, len(stacks) + 2)
    ax.set_xlim(tmin, tmax)
    ax.axvline(0, color="0.5", lw=0.5, ls="--")
    ax.set_xlabel("Time after P (s)")
    mo = f", moveout p={ref_slowness} s/deg" if moveout else ""
    ax.set_title(f"{components[0]} stacks, bin {bin_size} deg{mo}", fontsize=9)

    fig.suptitle(f"{sta}", fontsize=11)
    _finish(fig, path, show)
    return path


def plot_station_sections(rfs_file, out_dir, stations=None, fmt="png", **kwargs):
    """Record-section figure of every station of rfs.h5."""
    info, data = read_rf_file(rfs_file, stations=stations)
    components = list(info.get("components", ["R"]))
    paths = []
    for sta, entry in data.items():
        p = plot_station(sta, entry, os.path.join(out_dir, f"rf_{sta}.{fmt}"), components, **kwargs)
        if p:
            paths.append(p)
    if paths:
        print(f"[INFO] {len(paths)} record-section figures in {out_dir}")
    return paths


def plot_from_config(cfg):
    cfg = {**DEFAULT_PLOT_CONFIG, **cfg}
    keys = ("sort_by", "bin_size", "overlap", "moveout", "ref_slowness", "vp", "vpvs", "tmin", "tmax",
            "show_rejected", "scale", "show")
    return plot_station_sections(os.path.expanduser(cfg["input_file"]), os.path.expanduser(cfg["output_dir"]),
                                 stations=cfg.get("stations"), fmt=cfg.get("format", "png"),
                                 **{k: cfg[k] for k in keys})


# ------------------------------------------------------------------ #
# H-k                                                                  #
# ------------------------------------------------------------------ #

def plot_hk(sta, records, res, path, tmin=-5.0, tmax=30.0, show=False):
    from surfquakecore.receiver_functions.hk import theoretical_times
    recs = sorted([r for r in records if r.accepted], key=lambda r: r.baz)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, max(5.0, min(0.12 * len(recs) + 2, 20))),
                                   gridspec_kw={"width_ratios": [1, 1.2]})
    for i, r in enumerate(recs):
        _wiggle(ax1, r.time, 0.5 * _normalize(r.rf), i)
        t = theoretical_times(res["H"], res["k"], r.ray_param, res["vp"])
        for tt, c in zip(t, ("g", "m", "c")):
            ax1.plot([tt, tt], [i - 0.4, i + 0.4], color=c, lw=1.2)
    ax1.set_xlim(tmin, tmax)
    ax1.set_ylim(-1, len(recs))
    ticks = np.arange(0, len(recs), max(1, len(recs) // 15))
    ax1.set_yticks(ticks)
    ax1.set_yticklabels([f"{recs[i].baz:.0f}" for i in ticks], fontsize=7)
    ax1.set_ylabel("Back-azimuth (deg)")
    ax1.set_xlabel("Time after P (s)")
    ax1.set_title("Ps (green), PpPs (magenta), PpSs+PsPs (cyan)", fontsize=8)

    m = res["matrix"]
    im = ax2.pcolormesh(res["H_arr"], res["k_arr"], m, cmap="viridis", shading="auto")
    # square H-k panel, independent of the height of the record section, anchored at the top
    ax2.set_box_aspect(1)
    ax2.set_anchor("N")
    cax = ax2.inset_axes([1.04, 0.0, 0.04, 1.0])
    fig.colorbar(im, cax=cax, label="Stack amplitude")
    ax2.contour(res["H_arr"], res["k_arr"], res["error_mask"].astype(float), levels=[0.5], colors="w",
                linewidths=1.0)
    if len(res.get("H_boot", [])):
        ax2.scatter(res["H_boot"], res["k_boot"], s=4, c="k", alpha=0.3, lw=0)
    ax2.plot(res["H"], res["k"], "w+", ms=14, mew=2)
    ax2.set_xlabel("H (km)")
    ax2.set_ylabel("Vp/Vs")
    txt = f"H = {res['H']:.1f}"
    if np.isfinite(res["H_std"]):
        txt += f" ± {res['H_std']:.1f}"
    txt += f" km   Vp/Vs = {res['k']:.3f}"
    if np.isfinite(res["k_std"]):
        txt += f" ± {res['k_std']:.3f}"
    ax2.set_title(f"{txt}\nN = {res['n']}, Vp = {res['vp']} km/s", fontsize=9)
    fig.suptitle(sta)
    _finish(fig, path, show)


def _map_axes(fig, extent, use_cartopy=True):
    try:
        if not use_cartopy:
            raise ImportError
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, lw=0.5)
        ax.add_feature(cfeature.BORDERS, lw=0.3)
        gl = ax.gridlines(draw_labels=True, lw=0.2)
        gl.top_labels = gl.right_labels = False
        return ax, {"transform": ccrs.PlateCarree()}
    except Exception:
        ax = fig.add_subplot(1, 1, 1)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        return ax, {}


def _with_map_fallback(draw, path, show):
    """Draw with Cartopy; if that fails (e.g. coastlines cannot be downloaded offline), use plain axes."""
    try:
        _finish(draw(True), path, show)
    except Exception as e:
        plt.close("all")
        print(f"[WARN] Cartopy map failed ({type(e).__name__}: {e}); plotting without coastlines.")
        _finish(draw(False), path, show)


def plot_hk_map(csv_path, path, show=False):
    """Map of crustal thickness (colour) at each station from hk_results.csv."""
    from surfquakecore.receiver_functions.hk import read_hk_results
    res = read_hk_results(csv_path)
    if not res:
        return
    lons = np.array([v["loc"][0] for v in res.values()])
    lats = np.array([v["loc"][1] for v in res.values()])
    H = np.array([v["H"] for v in res.values()])
    pad = max(0.5, 0.1 * max(np.ptp(lons), np.ptp(lats)))
    extent = [lons.min() - pad, lons.max() + pad, lats.min() - pad, lats.max() + pad]

    def draw(use_cartopy):
        fig = plt.figure(figsize=(7, 6))
        ax, kw = _map_axes(fig, extent, use_cartopy)
        sc = ax.scatter(lons, lats, c=H, s=120, cmap="viridis_r", edgecolor="k", marker="^", zorder=5, **kw)
        for (sta, v), lo, la in zip(res.items(), lons, lats):
            ax.text(lo, la, f"  {sta}\n  {v['H']:.1f} km, {v['k']:.2f}", fontsize=7, zorder=6, **kw)
        fig.colorbar(sc, ax=ax, label="Crustal thickness H (km)", shrink=0.7)
        ax.set_title("H-k results")
        return fig

    _with_map_fallback(draw, path, show)


# ------------------------------------------------------------------ #
# CCP                                                                  #
# ------------------------------------------------------------------ #

def _sym_norm(data):
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return None
    if finite.size == 0:
        return None
    vmax = np.percentile(np.abs(finite), 98) or 1.0
    return mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def plot_ccp_profile(dist, depth, section, name, start, end, path, stations=None, plons=None, plats=None,
                     show=False):
    fig, ax = plt.subplots(figsize=(10, 5))
    # colour scale from depths below 5 km, so the direct P near the surface does not saturate it
    deep = np.asarray(depth) >= 5.0
    norm = _sym_norm(section[deep] if np.any(deep) else section)
    im = ax.pcolormesh(dist, depth, section, cmap="seismic_r", norm=norm, shading="auto")
    fig.colorbar(im, ax=ax, label="Amplitude", shrink=0.8)
    if stations and plons is not None:
        # stations within 0.1 deg of the profile, projected on it
        for sta, e in stations.items():
            d2 = (plons - e["stlo"]) ** 2 + (plats - e["stla"]) ** 2
            i = int(np.argmin(d2))
            if d2[i] < 0.1 ** 2:
                ax.plot(dist[i], depth[0], "kv", ms=8, clip_on=False)
                ax.text(dist[i], depth[0], sta.split(".")[-1], fontsize=7, ha="center", va="bottom")
    ax.set_ylim(depth[-1], depth[0])
    ax.set_xlabel("Distance along profile (km)")
    ax.set_ylabel("Depth (km)")
    ax.set_title(f"CCP profile {name}: ({start[0]:.2f}, {start[1]:.2f}) -> ({end[0]:.2f}, {end[1]:.2f})",
                 fontsize=9, pad=18)
    _finish(fig, path, show)


def plot_ccp_slice(vol, z, path, stations=None, show=False):
    iz = int(np.argmin(np.abs(vol["depth"] - z)))
    data = vol["stack"][iz]
    lon, lat = vol["lon"], vol["lat"]
    def draw(use_cartopy):
        fig = plt.figure(figsize=(7, 6))
        ax, kw = _map_axes(fig, [lon.min(), lon.max(), lat.min(), lat.max()], use_cartopy)
        im = ax.pcolormesh(lon, lat, data, cmap="seismic_r", norm=_sym_norm(data), shading="auto", **kw)
        fig.colorbar(im, ax=ax, label="Amplitude", shrink=0.7)
        if stations:
            for sta, e in stations.items():
                ax.plot(e["stlo"], e["stla"], "k^", ms=7, **kw)
        ax.set_title(f"CCP depth slice {vol['depth'][iz]:.1f} km")
        return fig

    _with_map_fallback(draw, path, show)
