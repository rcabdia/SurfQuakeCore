# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: rf_map.py
# Program: surfQuake & ISP
# Purpose: Global map of teleseismic events and stations for receiver functions (rf_map)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

"""
Azimuthal equidistant map centred on the centroid of the stations: distances from the network are
radii and back-azimuths are directions, so the event coverage used for receiver functions is read
directly. Events inside the distance and magnitude range are coloured by depth (or magnitude);
the rest are drawn in grey. A rose diagram shows the back-azimuth coverage.

With Cartopy a geographic map is drawn (land and ocean in different colours, Natural Earth data) in
the chosen projection: azimuthal equidistant (default, centred on the network), orthographic
(globe view centred on the network, only the hemisphere within 90 deg is visible), or a global
projection (robinson, mollweide, platecarree) centred on the network longitude. If Cartopy or the
Natural Earth data are not available, the azimuthal equidistant map is drawn as a polar plot
(radius = distance, angle = azimuth) without coastlines.
"""

import os

import numpy as np
from obspy import read_events, read_inventory
from obspy.geodetics import gps2dist_azimuth, locations2degrees

from surfquakecore.receiver_functions.rf_utils import match_any

DEFAULT_MAP_CONFIG = {
    "inventory_file": "/path/to/inventory.xml",
    "catalog_file": "/path/to/catalog.xml",
    "output_file": "/path/to/output/rf_event_map.png",
    "rf_file": None,
    "networks": "*",
    "stations": "*",
    "min_distance": 30.0,
    "max_distance": 90.0,
    "min_magnitude": 5.5,
    "color_by": "depth",
    "projection": "azimuthal_equidistant",
    "land_color": "#e8dcc4",
    "ocean_color": "#cfe3f3",
    "resolution": "110m",
    "distance_circles": [30, 60, 90, 120, 150],
    "baz_rose": True,
    "baz_bin": 10.0,
    "title": None,
    "show": False,
}


def network_centroid(lats, lons):
    """Centroid on the sphere of a set of points (deg)."""
    la, lo = np.radians(lats), np.radians(lons)
    x, y, z = np.mean(np.cos(la) * np.cos(lo)), np.mean(np.cos(la) * np.sin(lo)), np.mean(np.sin(la))
    return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))


def _circle(lat0, lon0, radius_deg, n=361):
    """Points at radius_deg from (lat0, lon0)."""
    from surfquakecore.receiver_functions.ccp import destination
    lats, lons = destination(lat0, lon0, np.linspace(0, 360, n), radius_deg * 111.19)
    return lats, lons


def _rf_events(rf_file):
    """Event ids (origin time strings) with at least one accepted receiver function in rfs.h5."""
    from surfquakecore.receiver_functions.rf_utils import read_rf_file
    _, stations = read_rf_file(rf_file, accepted_only=True)
    return {r.event_id[:15] for e in stations.values() for r in e["rfs"]}


def collect(cfg):
    """Stations, centroid and event table (lat, lon, depth, mag, dist, baz, used)."""
    inv = read_inventory(os.path.expanduser(cfg["inventory_file"]))
    sta = [(s.latitude, s.longitude, f"{n.code}.{s.code}") for n in inv if match_any(n.code, cfg.get("networks"))
           for s in n if match_any(s.code, cfg.get("stations"))]
    if not sta:
        raise ValueError("No stations selected from the inventory")
    slat, slon, names = np.array([s[0] for s in sta]), np.array([s[1] for s in sta]), [s[2] for s in sta]
    clat, clon = network_centroid(slat, slon)

    cat = read_events(os.path.expanduser(cfg["catalog_file"]))
    used_ids = _rf_events(os.path.expanduser(cfg["rf_file"])) if cfg.get("rf_file") else None
    rows = []
    for ev in cat:
        o = ev.preferred_origin() or (ev.origins[0] if ev.origins else None)
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        if o is None or o.latitude is None:
            continue
        mag = m.mag if m is not None else np.nan
        dist = locations2degrees(clat, clon, o.latitude, o.longitude)
        # back-azimuth at the centroid = azimuth from the centroid to the event
        _, az_c2e, _ = gps2dist_azimuth(clat, clon, o.latitude, o.longitude)
        if used_ids is not None:
            used = o.time.strftime("%Y%m%dT%H%M%S") in used_ids
        else:
            used = (cfg["min_distance"] <= dist <= cfg["max_distance"]) and \
                   (np.isnan(mag) or mag >= cfg["min_magnitude"])
        rows.append((o.latitude, o.longitude, (o.depth or 0.0) / 1000.0, mag, dist, az_c2e, used))
    ev = np.array(rows, dtype=float).reshape(-1, 7)
    return {"slat": slat, "slon": slon, "names": names, "clat": clat, "clon": clon, "events": ev}


def plot_event_map(cfg):
    cfg = {**DEFAULT_MAP_CONFIG, **cfg}
    import matplotlib.pyplot as plt
    from surfquakecore.receiver_functions.rf_plot import _finish

    d = collect(cfg)
    ev = d["events"]
    used = ev[:, 6].astype(bool) if len(ev) else np.zeros(0, bool)
    color_by = str(cfg.get("color_by", "depth")).lower()
    cval = ev[:, 2] if color_by == "depth" else ev[:, 3]
    clabel = "Depth (km)" if color_by == "depth" else "Magnitude"

    def mag_size(m):
        """Marker area growing with magnitude (M5.5 ~ 10, M6 ~ 24, M7 ~ 81, M8 ~ 192 pt^2)."""
        return 3.0 * np.clip(np.asarray(m, dtype=float) - 4.0, 0.5, None) ** 3

    sizes = mag_size(np.nan_to_num(ev[:, 3], nan=5.5)) if len(ev) else np.zeros(0)
    circles = cfg.get("distance_circles") or []
    rmin, rmax = cfg["min_distance"], cfg["max_distance"]
    title = cfg.get("title") or (f"{len(ev)} events, {int(used.sum())} "
                                 f"{'with accepted RFs' if cfg.get('rf_file') else f'in {rmin:g}-{rmax:g} deg'}"
                                 f" | centre {d['clat']:.2f}, {d['clon']:.2f}")

    def draw(use_cartopy):
        rose = bool(cfg.get("baz_rose", True))
        fig = plt.figure(figsize=(13 if rose else 9, 8.5))
        rect = [0.02, 0.11, 0.62 if rose else 0.86, 0.80]
        if use_cartopy:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            from matplotlib.patches import PathPatch
            from matplotlib.path import Path
            pc = ccrs.PlateCarree()
            proj_name = str(cfg.get("projection", "azimuthal_equidistant")).lower()
            azimuthal = proj_name in ("azimuthal_equidistant", "azeq", "orthographic", "ortho")
            if proj_name in ("azimuthal_equidistant", "azeq"):
                proj = ccrs.AzimuthalEquidistant(central_longitude=d["clon"], central_latitude=d["clat"])
            elif proj_name in ("orthographic", "ortho"):
                proj = ccrs.Orthographic(central_longitude=d["clon"], central_latitude=d["clat"])
            elif proj_name == "robinson":
                proj = ccrs.Robinson(central_longitude=d["clon"])
            elif proj_name == "mollweide":
                proj = ccrs.Mollweide(central_longitude=d["clon"])
            elif proj_name in ("platecarree", "plate_carree"):
                proj = ccrs.PlateCarree(central_longitude=d["clon"])
            else:
                raise ValueError(f"Unknown projection '{proj_name}' (azimuthal_equidistant, orthographic, "
                                 f"robinson, mollweide, platecarree)")
            ax = fig.add_axes(rect, projection=proj)
            ax.set_global()
            res = cfg.get("resolution", "110m")
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", res),
                           facecolor=cfg.get("ocean_color", "#cfe3f3"), edgecolor="none", zorder=0)
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", res),
                           facecolor=cfg.get("land_color", "#e8dcc4"), edgecolor="none", zorder=0)
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "coastline", res),
                           facecolor="none", edgecolor="0.3", lw=0.4, zorder=1)
            ax.gridlines(lw=0.2, color="0.5", alpha=0.6)

            def ring_xy(r):
                la, lo = _circle(d["clat"], d["clon"], r)
                xy = ax.projection.transform_points(pc, lo, la)[:, :2]
                return xy[np.all(np.isfinite(xy), axis=1)]

            if azimuthal:
                # rings in projected coordinates (filling them in geodetic coordinates is ambiguous);
                # the orthographic view only shows one hemisphere, so rings are limited to < 90 deg
                lim = 89.5 if proj_name in ("orthographic", "ortho") else 180.0
                outer, inner = ring_xy(min(rmax, lim)), ring_xy(min(rmin, lim))[::-1]
                if len(outer) > 2 and len(inner) > 2:
                    verts = np.vstack([outer, outer[:1], inner, inner[:1]])
                    codes = ([Path.MOVETO] + [Path.LINETO] * (len(outer) - 1) + [Path.CLOSEPOLY] +
                             [Path.MOVETO] + [Path.LINETO] * (len(inner) - 1) + [Path.CLOSEPOLY])
                    ax.add_patch(PathPatch(Path(verts, codes), facecolor="#ffb000", alpha=0.18, lw=0,
                                           transform=ax.projection, zorder=1))
                for r in circles:
                    if r >= lim:
                        continue
                    xy = ring_xy(r)
                    ax.plot(xy[:, 0], xy[:, 1], color="0.25", lw=0.6, ls="--", transform=ax.projection,
                            zorder=2)
                    # label at the point of the ring north of the centre (azimuth 0)
                    ax.text(xy[0, 0], xy[0, 1], f"{r:g}°", fontsize=7, color="0.15", ha="center",
                            va="bottom", transform=ax.projection, zorder=6)
            else:
                # global projections: circles as geodesic lines (they can cross the map edge),
                # the distance range used is marked with solid orange circles
                for r in circles:
                    la, lo = _circle(d["clat"], d["clon"], r)
                    ax.plot(lo, la, color="0.25", lw=0.6, ls="--", transform=ccrs.Geodetic(), zorder=2)
                for r in (rmin, rmax):
                    la, lo = _circle(d["clat"], d["clon"], r)
                    ax.plot(lo, la, color="#e08000", lw=1.4, transform=ccrs.Geodetic(), zorder=2)
            kw = {"transform": pc}
            xy_ev = (ev[:, 1], ev[:, 0])
            xy_st = (d["slon"], d["slat"])
        else:
            ax = fig.add_axes(rect, projection="polar")
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_rlim(0, 180)
            ax.set_rticks(circles)
            ax.set_yticklabels([f"{r:g}°" for r in circles], fontsize=7)
            th = np.linspace(0, 2 * np.pi, 361)
            ax.fill_between(th, rmin, rmax, color="#ffd27f", alpha=0.25, zorder=0)
            ax.grid(ls="--", lw=0.5)
            kw = {}
            xy_ev = (np.radians(ev[:, 5]), ev[:, 4])
            xy_st = (np.zeros(1), np.zeros(1))
        ax.scatter(xy_ev[0][~used], xy_ev[1][~used], s=sizes[~used], c="0.6", alpha=0.5, lw=0, zorder=3,
                   label="other events", **kw)
        sc = ax.scatter(xy_ev[0][used], xy_ev[1][used], s=sizes[used], c=cval[used], cmap="plasma_r",
                        edgecolor="k", lw=0.3, zorder=4, label="events used", **kw)
        ax.scatter(*xy_st, marker="^", s=90, c="#1a9850", edgecolor="k", zorder=5, label="stations", **kw)
        if used.any():
            cax = fig.add_axes([rect[0] + 0.1, 0.03, rect[2] - 0.2, 0.018])
            fig.colorbar(sc, cax=cax, orientation="horizontal", label=clabel)
        handles, labels = ax.get_legend_handles_labels()
        # magnitude size key
        mags = ev[np.isfinite(ev[:, 3]), 3] if len(ev) else np.zeros(0)
        if mags.size:
            # rounded to 0.5 magnitude units
            keys = np.unique(np.round(np.array([mags.min(), np.median(mags), mags.max()]) * 2) / 2)
            from matplotlib.lines import Line2D
            for m in keys:
                handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="none", markeredgecolor="k",
                                      markersize=float(np.sqrt(mag_size(m)))))
                labels.append(f"M {m:.1f}")
        if rose:
            fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.70, 0.93), fontsize=9, frameon=False)
        else:
            fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=9, frameon=False)
        fig.text(rect[0] + rect[2] / 2, 0.975, title, ha="center", fontsize=10)

        if rose:
            rax = fig.add_axes([0.70, 0.30, 0.27, 0.40], projection="polar")
            rax.set_theta_zero_location("N")
            rax.set_theta_direction(-1)
            width = float(cfg.get("baz_bin", 10.0))
            edges = np.arange(0, 360 + width, width)
            counts, _ = np.histogram(ev[used, 5] % 360 if used.any() else [], bins=edges)
            rax.bar(np.radians(edges[:-1] + width / 2), counts, width=np.radians(width), color="#3182bd",
                    edgecolor="k", lw=0.3)
            rax.set_title("Back-azimuth coverage\n(events used)", fontsize=9)
            from matplotlib.ticker import MaxNLocator
            rax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
            rax.tick_params(labelsize=7)
        return fig

    out = os.path.abspath(os.path.expanduser(cfg["output_file"]))
    try:
        import importlib.util
        if importlib.util.find_spec("cartopy") is None:
            raise ImportError("cartopy not installed")
        fig = draw(True)
        _finish(fig, out, cfg.get("show", False))
    except Exception as e:
        plt.close("all")
        if not isinstance(e, ImportError):
            print(f"[WARN] Cartopy map failed ({type(e).__name__}: {e}); drawing the polar version.")
        _finish(draw(False), out, cfg.get("show", False))
    print(f"[INFO] Event map written to {out}")
    return out
