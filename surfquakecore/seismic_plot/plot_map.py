# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: plot_map.py
# Program: surfQuake
# Date: December 2026
# Purpose: Seismicity map from a QuakeML catalog (ported from ISP EventLocationFrame.plot_map)
# Author: Roberto Cabieces
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------

"""
Seismicity map of a QuakeML catalog (e.g. ``catalog.xml`` written by ``surfquake buildcatalog``).

* epicentres coloured by depth (or origin time) and sized by magnitude, as in ISP
* depth cross-sections along longitude and latitude next to the map
* focal mechanisms as beachballs: moment tensor (MTI) and first polarity (FOCMEC)
* stations of an inventory (all of them or only the ones with picks in the plotted events)
* events filtered by time, region, depth, magnitude, quality and focal mechanism

Basemap, in this order, so a map is always produced:

1. GEBCO topography from its WMS service (``basemap = gebco``), when it answers
2. Natural Earth land / sea in two colours with coastline and borders (downloaded once by cartopy, then cached)
3. sea colour only, if Natural Earth is not available either (offline and nothing cached)

Everything is set in an ini file (``surfquake make_config -c map_config``); any key left out takes its default.
"""

import configparser
import io
import logging
import math
import os
from dataclasses import dataclass, field, fields
from typing import List, Optional

import numpy as np
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy
from obspy import Inventory, UTCDateTime, read_inventory
from obspy.core.event import Catalog, Event

from surfquakecore.utils.manage_catalog import (WriteCatalog, mechanism_kind, parse_time, preferred_magnitude,
                                                preferred_origin)

log = logging.getLogger("surfquake.plotmap")

GEBCO_WMS_URL = "https://wms.gebco.net/mapserv?"
GEBCO_LAYER = "GEBCO_LATEST"


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def _float_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "auto"):
        return None
    return float(text)


def _bool(value):
    text = str(value).strip().lower()
    if text in ("true", "yes", "1", "on"):
        return True
    if text in ("false", "no", "0", "off"):
        return False
    raise ValueError(f"'{value}' is not a boolean (True / False)")


def _text_or_none(value):
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() == "none" else text


@dataclass
class MapConfig:
    """All the options of the map, with their defaults. Sections of the ini file in the comments."""
    # [Filter]
    starttime: Optional[str] = None
    endtime: Optional[str] = None
    lat_min: Optional[float] = None
    lat_max: Optional[float] = None
    lon_min: Optional[float] = None
    lon_max: Optional[float] = None
    depth_min: Optional[float] = None
    depth_max: Optional[float] = None
    mag_min: Optional[float] = None
    mag_max: Optional[float] = None
    max_rms: Optional[float] = None
    max_gap: Optional[float] = None
    min_phases: Optional[float] = None
    max_horizontal_error: Optional[float] = None
    mechanism: str = "any"
    # [Map]
    extent: Optional[str] = None
    margin: float = 0.25
    stations_in_extent: bool = True
    basemap: str = "gebco"
    wms_url: str = GEBCO_WMS_URL
    wms_layer: str = GEBCO_LAYER
    wms_timeout: float = 20.0
    resolution: str = "10m"
    land_color: str = "#efefdb"
    sea_color: str = "#97b6e1"
    coastline: bool = True
    borders: bool = True
    gridlines: bool = True
    title: Optional[str] = None
    # [Events]
    color_by: str = "depth"
    cmap: str = "rainbow_r"
    color_min: Optional[float] = None
    color_max: Optional[float] = None
    size_scale: float = 0.5
    default_magnitude: float = 2.5
    edgecolor: str = "black"
    alpha: float = 0.9
    cross_sections: bool = True
    section_visible_only: bool = True
    magnitude_legend: bool = True
    # [Mechanisms]
    mechanisms: str = "preferred"
    layout: str = "ring"
    beach_size: float = 0.06
    max_mechanisms: int = 50
    mti_color: str = "#1f4e9c"
    focmec_color: str = "#c0392b"
    beach_label: str = "none"
    # [Stations]
    stations: str = "all"
    station_names: bool = True
    station_size: float = 75.0
    station_color: str = "black"
    # [Figure]
    width: float = 12.0
    height: float = 10.0
    dpi: int = 300

    _SECTIONS = {
        "Filter": ["starttime", "endtime", "lat_min", "lat_max", "lon_min", "lon_max", "depth_min", "depth_max",
                   "mag_min", "mag_max", "max_rms", "max_gap", "min_phases", "max_horizontal_error", "mechanism"],
        "Map": ["extent", "margin", "stations_in_extent", "basemap", "wms_url", "wms_layer", "wms_timeout",
                "resolution", "land_color", "sea_color", "coastline", "borders", "gridlines", "title"],
        "Events": ["color_by", "cmap", "color_min", "color_max", "size_scale", "default_magnitude", "edgecolor",
                   "alpha", "cross_sections", "section_visible_only", "magnitude_legend"],
        "Mechanisms": ["mechanisms", "layout", "beach_size", "max_mechanisms", "mti_color", "focmec_color",
                       "beach_label"],
        "Stations": ["stations", "station_names", "station_size", "station_color"],
        "Figure": ["width", "height", "dpi"],
    }
    _CHOICES = {
        "mechanism": ("any", "with", "mti", "focmec", "without"),
        "basemap": ("gebco", "simple"),
        "resolution": ("10m", "50m", "110m"),
        "color_by": ("depth", "time"),
        "mechanisms": ("preferred", "mti", "focmec", "both", "none"),
        "layout": ("ring", "offset", "epicenter"),
        "beach_label": ("none", "date", "magnitude"),
        "stations": ("all", "used", "none"),
    }

    @classmethod
    def from_file(cls, path: Optional[str], other_sections=()) -> "MapConfig":
        """other_sections: sections read by another tool from the same file (e.g. cat_stats), not reported."""
        cfg = cls()
        if path is None:
            return cfg
        if not os.path.isfile(path):
            raise FileNotFoundError(f"map config file not found: {path}")
        # no inline comments: colours are written as #rrggbb
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str  # keep the case of the keys
        parser.read(path)
        types = {f.name: f.type for f in fields(cls)}
        for section in parser.sections():
            if section in other_sections:
                continue
            if section not in cls._SECTIONS:
                log.warning(f"map config: unknown section [{section}] ignored")
                continue
            for key, raw in parser.items(section):
                if key not in cls._SECTIONS[section]:
                    log.warning(f"map config: unknown key '{key}' in [{section}] ignored")
                    continue
                if raw.strip() == "" and "Optional" not in str(types[key]):
                    continue  # empty: keep the default
                try:
                    setattr(cfg, key, cls._convert(types[key], raw))
                except ValueError as error:
                    raise ValueError(f"map config [{section}] {key} = {raw}: {error}")
        cfg.validate()
        return cfg

    @staticmethod
    def _convert(kind, raw):
        kind = str(kind)
        if "Optional[float]" in kind:
            return _float_or_none(raw)
        if "Optional[str]" in kind:
            return _text_or_none(raw)
        if "bool" in kind:
            return _bool(raw)
        if "int" in kind:
            return int(float(raw))
        if "float" in kind:
            return float(raw)
        return str(raw).strip()

    def validate(self):
        for key, choices in self._CHOICES.items():
            value = str(getattr(self, key)).lower()
            if value not in choices:
                raise ValueError(f"{key} = {getattr(self, key)}: use one of {', '.join(choices)}")
            setattr(self, key, value)
        for low, high in (("lat_min", "lat_max"), ("lon_min", "lon_max"), ("depth_min", "depth_max"),
                          ("mag_min", "mag_max"), ("color_min", "color_max")):
            a, b = getattr(self, low), getattr(self, high)
            if a is not None and b is not None and a > b:
                raise ValueError(f"{low} ({a}) is larger than {high} ({b})")
        for key in ("starttime", "endtime"):
            if getattr(self, key) is not None and parse_time(getattr(self, key)) is None:
                raise ValueError(f"{key} = {getattr(self, key)}: use YYYY-MM-DD HH:MM:SS")
        if self.extent is not None:
            self.extent_values()
        if self.beach_size <= 0 or self.size_scale <= 0:
            raise ValueError("beach_size and size_scale must be > 0")

    def extent_values(self) -> Optional[List[float]]:
        """[lon_min, lon_max, lat_min, lat_max] from 'extent', None for automatic."""
        if self.extent is None or self.extent.lower() == "auto":
            return None
        try:
            values = [float(v) for v in self.extent.replace(";", ",").split(",")]
        except ValueError:
            values = []
        if len(values) != 4 or values[0] >= values[1] or values[2] >= values[3]:
            raise ValueError(f"extent = {self.extent}: use lon_min, lon_max, lat_min, lat_max or auto")
        return values


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------
def load_catalog(path: str) -> Catalog:
    """QuakeML (or any ObsPy readable catalog, or catalog_obj.pkl)."""
    return WriteCatalog(path).catalog


@dataclass
class _EventInfo:
    event: Event
    time: UTCDateTime
    lat: float
    lon: float
    depth: float  # km
    mag: Optional[float]
    mag_type: Optional[str]
    rms: Optional[float]
    gap: Optional[float]
    n_phases: int
    h_error: Optional[float]
    stations: set = field(default_factory=set)

    @classmethod
    def from_event(cls, ev: Event) -> Optional["_EventInfo"]:
        o = preferred_origin(ev)
        if o is None or o.time is None or o.latitude is None or o.longitude is None:
            return None
        m = preferred_magnitude(ev)
        q = o.quality
        n_phases = q.used_phase_count if q is not None and q.used_phase_count is not None else len(o.arrivals)
        h_error = None
        if o.origin_uncertainty is not None:
            h_error = o.origin_uncertainty.max_horizontal_uncertainty
            if h_error is not None:
                h_error *= 1e-3  # m -> km
        picks = {str(p.resource_id): p for p in ev.picks}
        stations = set()
        for a in o.arrivals:
            p = picks.get(str(a.pick_id))
            code = getattr(a, "station", None) or (p.waveform_id.station_code if p and p.waveform_id else None)
            if code:
                stations.add(code)
        return cls(event=ev, time=o.time, lat=o.latitude, lon=o.longitude,
                   depth=(o.depth or 0.0) * 1e-3, mag=m.mag if m is not None else None,
                   mag_type=m.magnitude_type if m is not None else None,
                   rms=q.standard_error if q is not None else None,
                   gap=q.azimuthal_gap if q is not None else None, n_phases=n_phases,
                   h_error=h_error, stations=stations)

    def mechanisms(self, kind: str):
        return [fm for fm in self.event.focal_mechanisms if mechanism_kind(fm) == kind]


def filter_catalog(catalog: Catalog, cfg: MapConfig):
    """:return: list of _EventInfo that pass the [Filter] options, and a dict with the reasons of rejection."""
    start = parse_time(cfg.starttime) if cfg.starttime else None
    end = parse_time(cfg.endtime) if cfg.endtime else None
    rejected = {}

    def out(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    def outside(value, low, high):
        if low is None and high is None:
            return False
        if value is None:
            return True
        return (low is not None and value < low) or (high is not None and value > high)

    selected = []
    for ev in catalog:
        info = _EventInfo.from_event(ev)
        if info is None:
            out("no valid origin")
            continue
        if (start is not None and info.time < start) or (end is not None and info.time > end):
            out("time")
            continue
        if outside(info.lat, cfg.lat_min, cfg.lat_max) or outside(info.lon, cfg.lon_min, cfg.lon_max):
            out("region")
            continue
        if outside(info.depth, cfg.depth_min, cfg.depth_max):
            out("depth")
            continue
        if outside(info.mag, cfg.mag_min, cfg.mag_max):
            out("magnitude")
            continue
        if cfg.max_rms is not None and (info.rms is None or info.rms > cfg.max_rms):
            out("rms")
            continue
        if cfg.max_gap is not None and (info.gap is None or info.gap > cfg.max_gap):
            out("azimuthal gap")
            continue
        if cfg.min_phases is not None and info.n_phases < cfg.min_phases:
            out("number of phases")
            continue
        if cfg.max_horizontal_error is not None and (info.h_error is None or info.h_error > cfg.max_horizontal_error):
            out("horizontal error")
            continue
        has_mti, has_foc = bool(info.mechanisms("MTI")), bool(info.mechanisms("FOCMEC"))
        if (cfg.mechanism == "with" and not (has_mti or has_foc)) or (cfg.mechanism == "mti" and not has_mti) \
                or (cfg.mechanism == "focmec" and not has_foc) or (cfg.mechanism == "without" and (has_mti or has_foc)):
            out("focal mechanism")
            continue
        selected.append(info)
    selected.sort(key=lambda e: e.time)
    return selected, rejected


# ---------------------------------------------------------------------------
# stations
# ---------------------------------------------------------------------------
def _station_coordinates(inventory: Inventory):
    """{code: (lon, lat)} (first network wins when a station code is repeated)."""
    coords = {}
    for net in inventory:
        for sta in net:
            if sta.latitude is None or sta.longitude is None:
                continue
            coords.setdefault(sta.code, (sta.longitude, sta.latitude))
    return coords


# ---------------------------------------------------------------------------
# map
# ---------------------------------------------------------------------------
class SeismicMap:
    """
    Seismicity map of a catalog.

    Usage:
        cfg = MapConfig.from_file("map_config.ini")        # or MapConfig() for the defaults
        sm = SeismicMap(load_catalog("catalog.xml"), cfg, inventory=read_inventory("stations.xml"))
        fig = sm.plot()
        sm.save("map.png")       # or plt.show()
    """

    def __init__(self, catalog: Catalog, config: Optional[MapConfig] = None, inventory: Optional[Inventory] = None):
        self.cfg = config or MapConfig()
        self.cfg.validate()
        self.catalog = catalog
        self.inventory = inventory
        self.events, self.rejected = filter_catalog(catalog, self.cfg)
        self.fig = None
        self.ax = None
        self.basemap_used = None
        self.n_mechanisms = {"MTI": 0, "FOCMEC": 0}
        self.n_stations = 0

        log.info(f"{len(catalog)} events in the catalog, {len(self.events)} after filtering")
        for reason, count in self.rejected.items():
            log.info(f"  {count} events left out by {reason}")

    # ---- public -------------------------------------------------------------
    def filtered_catalog(self) -> Catalog:
        return Catalog(events=[e.event for e in self.events])

    def plot(self, basemap: Optional[str] = None):
        """Draw the figure; basemap overrides the config ('gebco' or 'simple'). :return: the figure."""
        import cartopy.crs as ccrs

        if len(self.events) == 0:
            raise ValueError("no event to plot: check the catalog and the [Filter] options")
        cfg = self.cfg
        basemap = basemap or cfg.basemap
        stations = self._stations()
        extent = self._extent(stations)
        self._obstacles = list(stations.values())
        self._station_labels = []
        mech_items = self._mechanism_items()
        width = cfg.beach_size * (extent[1] - extent[0])
        positions = self._beach_positions(mech_items, extent, width)
        if positions and cfg.extent_values() is None:  # automatic extent: make room for the beachballs
            pad = 0.6 * width
            extent = [min(extent[0], min(x for x, _ in positions) - pad),
                      max(extent[1], max(x for x, _ in positions) + pad),
                      min(extent[2], min(y for _, y in positions) - pad),
                      max(extent[3], max(y for _, y in positions) + pad)]

        self.fig = plt.figure(figsize=(cfg.width, cfg.height))
        self.ax = self.fig.add_axes([0.06, 0.30 if cfg.cross_sections else 0.08, 0.66, 0.62],
                                    projection=ccrs.PlateCarree())
        self.ax.set_extent(extent, crs=ccrs.PlateCarree())
        self.basemap_used = self._add_basemap(extent, basemap)

        lon = np.array([e.lon for e in self.events])
        lat = np.array([e.lat for e in self.events])
        depth = np.array([e.depth for e in self.events])
        sizes = self._sizes()
        color, label = self._color_values()
        by_depth = cfg.color_by == "depth"
        norm = plt.Normalize(vmin=cfg.color_min if by_depth and cfg.color_min is not None else np.nanmin(color),
                             vmax=cfg.color_max if by_depth and cfg.color_max is not None else np.nanmax(color))
        if norm.vmin == norm.vmax:
            norm.vmin, norm.vmax = norm.vmin - 1.0, norm.vmax + 1.0
        cmap = plt.get_cmap(cfg.cmap)
        kw = dict(s=sizes, c=color, cmap=cmap, norm=norm, edgecolors=cfg.edgecolor, linewidths=0.5, alpha=cfg.alpha)

        # largest events first so the small ones stay visible on top
        order = np.argsort(-sizes)
        scatter = self.ax.scatter(lon[order], lat[order], transform=ccrs.PlateCarree(), zorder=4,
                                  **{**kw, "s": sizes[order], "c": color[order]})

        if stations:
            self._plot_stations(stations)
        if cfg.gridlines:
            self._gridlines()
        self._plot_mechanisms(mech_items, positions, width)

        # side panels, colorbar and legend: created here, placed by _layout_panels() against the final
        # (aspect-constrained) map box, and placed again whenever the map limits or the window size change
        self.ax_lat = self.ax_lon = None
        self._sections = {}
        self._data = dict(lon=lon, lat=lat, depth=depth, sizes=sizes, color=color)
        if cfg.cross_sections:
            self.ax_lat = self.fig.add_axes([0, 0, 0.1, 0.1])
            self.ax_lon = self.fig.add_axes([0, 0, 0.1, 0.1])
            sec_kw = {**kw, "s": sizes[order], "c": color[order]}
            self._sections["lat"] = self.ax_lat.scatter(depth[order], lat[order], **sec_kw)
            self._sections["lon"] = self.ax_lon.scatter(lon[order], depth[order], **sec_kw)
            self._order = order
            self.ax_lat.set_ylim(extent[2], extent[3])
            self.ax_lat.yaxis.tick_right()
            self.ax_lat.yaxis.set_label_position("right")
            self.ax_lat.set_xlabel("Depth (km)")
            self.ax_lat.set_ylabel("Latitude")
            self.ax_lat.grid(alpha=0.3)
            self.ax_lon.set_xlim(extent[0], extent[1])
            self.ax_lon.set_xlabel("Longitude")
            self.ax_lon.set_ylabel("Depth (km)")
            self.ax_lon.grid(alpha=0.3)
            dmin, dmax = self._depth_limits(depth)
            self.ax_lat.set_xlim(dmin, dmax)
            self.ax_lon.set_ylim(dmax, dmin)
        self.cax = self.fig.add_axes([0, 0, 0.1, 0.1])
        cb = self.fig.colorbar(scatter, cax=self.cax, orientation="vertical", label=label)
        if cfg.color_by == "time":
            cb.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        self._legend = self._legends(scatter, cfg.cross_sections)
        self.ax.set_title(self._title(), fontsize=12, pad=24 if cfg.gridlines else 8)
        self._layout_panels()
        self._update_sections()
        self._update_station_labels()
        self._connect_zoom()
        return self.fig

    # ---- zoom / pan / resize ----------------------------------------------------
    def _layout_panels(self):
        """
        Map box, sections, colorbar and legend for the current window size: the room for tick labels, the
        colorbar and the titles is kept in inches (so a narrow or small window does not push panels out of the
        figure) and the map gets the rest; then everything is aligned with the map box as drawn (its aspect).
        """
        fig_w, fig_h = self.fig.get_size_inches()
        sections = self.ax_lat is not None
        gap = 0.12 / fig_w
        lat_w = min(0.16, 1.9 / fig_w) if sections else 0.0
        lon_h = min(0.16, 1.6 / fig_h) if sections else 0.0
        cb_space = (0.85 if sections else 0.15) / fig_w  # latitude tick labels + "Latitude" before the colorbar
        cb_w = 0.18 / fig_w
        left = 0.8 / fig_w
        right = (gap if sections else 0.0) + lat_w + cb_space + cb_w + 0.75 / fig_w  # colorbar label
        top = 0.95 / fig_h  # title + gridline labels
        bottom = (lon_h + 0.85 / fig_h) if sections else 0.55 / fig_h
        if sections and self._legend is not None:
            # the legend sits below the latitude section: one column if it fits, else two, and the map
            # leaves room for it
            legend_h = self._fit_legend(bottom * fig_h - 0.65)
            bottom = max(bottom, (legend_h + 0.65) / fig_h)
        self.ax.set_position([left, bottom, max(0.2, 1 - left - right), max(0.2, 1 - top - bottom)])
        self.ax.apply_aspect()
        pos = self.ax.get_position()
        if sections:
            self.ax_lat.set_position([pos.x1 + gap, pos.y0, lat_w, pos.height])
            self.ax_lon.set_position([pos.x0, pos.y0 - 0.3 / fig_h - lon_h, pos.width, lon_h])
            self.cax.set_position([pos.x1 + gap + lat_w + cb_space, pos.y0, cb_w, pos.height])
            if self._legend is not None:
                self._legend.set_bbox_to_anchor((pos.x1 + gap, pos.y0 - 0.55 / fig_h),
                                                transform=self.fig.transFigure)
        else:
            self.cax.set_position([pos.x1 + cb_space, pos.y0, cb_w, pos.height])

    def _fit_legend(self, room_inches) -> float:
        """Two columns when the legend is taller than room_inches. :return: legend height in inches."""
        try:
            renderer = self.fig.canvas.get_renderer()
            self._legend.set_ncols(1)
            height = self._legend.get_window_extent(renderer).height / self.fig.dpi
            if height > room_inches:
                self._legend.set_ncols(2)
                height = self._legend.get_window_extent(renderer).height / self.fig.dpi
            return height
        except Exception:  # some backends have no renderer before the first draw
            return 0.0

    def _update_station_labels(self):
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        for label, x, y in self._station_labels:
            label.set_visible(x0 <= x <= x1 and y0 <= y <= y1)

    def _update_sections(self):
        """Sections show only the events inside the visible map window (section_visible_only)."""
        if self.ax_lat is None:
            return
        d, o = self._data, self._order
        lon, lat, depth, sizes, color = (d[k][o] for k in ("lon", "lat", "depth", "sizes", "color"))
        if self.cfg.section_visible_only:
            x0, x1 = sorted(self.ax.get_xlim())
            y0, y1 = sorted(self.ax.get_ylim())
            inside = (lon >= x0) & (lon <= x1) & (lat >= y0) & (lat <= y1)
        else:
            inside = np.ones(lon.size, dtype=bool)
        for key, xy in (("lat", np.c_[depth, lat]), ("lon", np.c_[lon, depth])):
            sc = self._sections[key]
            sc.set_offsets(xy[inside] if inside.any() else np.empty((0, 2)))
            sc.set_sizes(sizes[inside])
            sc.set_array(color[inside])

    def _connect_zoom(self):
        """Map limits drive the sections (and the sections drive the map): zoom, pan, Home / Back / Forward."""
        self._syncing = False
        self.ax.callbacks.connect("xlim_changed", self._on_map_limits)
        self.ax.callbacks.connect("ylim_changed", self._on_map_limits)
        if self.ax_lat is not None:
            self.ax_lon.callbacks.connect("xlim_changed", self._on_section_limits)
            self.ax_lat.callbacks.connect("ylim_changed", self._on_section_limits)
        self.fig.canvas.mpl_connect("resize_event", self._on_resize)

    def _on_map_limits(self, _ax=None):
        if self._syncing:
            return
        self._syncing = True
        try:
            if self.ax_lat is not None:
                self.ax_lon.set_xlim(self.ax.get_xlim())
                self.ax_lat.set_ylim(self.ax.get_ylim())
            self._update_sections()
            self._update_station_labels()
            self._layout_panels()
        finally:
            self._syncing = False

    def _on_section_limits(self, _ax=None):
        if self._syncing:
            return
        self._syncing = True
        try:
            self.ax.set_xlim(self.ax_lon.get_xlim())
            self.ax.set_ylim(self.ax_lat.get_ylim())
            self.ax_lon.set_xlim(self.ax.get_xlim())
            self.ax_lat.set_ylim(self.ax.get_ylim())
            self._update_sections()
            self._update_station_labels()
            self._layout_panels()
        finally:
            self._syncing = False

    def _on_resize(self, _event=None):
        self._layout_panels()
        self.fig.canvas.draw_idle()

    def save(self, path: str, dpi: Optional[int] = None):
        """Save the figure; if the GEBCO tiles fail while rendering, the map is redrawn with the simple basemap."""
        if self.fig is None:
            self.plot()
        try:
            self.fig.savefig(path, dpi=dpi or self.cfg.dpi, bbox_inches="tight")
        except Exception as error:
            if self.basemap_used != "gebco":
                raise
            log.warning(f"GEBCO tiles failed while rendering ({type(error).__name__}: {error}); "
                        f"drawing the simple basemap")
            plt.close(self.fig)
            self.plot(basemap="simple")
            self.fig.savefig(path, dpi=dpi or self.cfg.dpi, bbox_inches="tight")
        log.info(f"map saved to {path}")
        return path

    # ---- pieces ---------------------------------------------------------------
    def _stations(self):
        if self.inventory is None or self.cfg.stations == "none":
            return {}
        coords = _station_coordinates(self.inventory)
        if self.cfg.stations == "used":
            used = set().union(*(e.stations for e in self.events)) if self.events else set()
            missing = sorted(used - set(coords))
            if missing:
                log.warning(f"stations with picks but not in the inventory: {', '.join(missing)}")
            coords = {k: v for k, v in coords.items() if k in used}
        return coords

    def _extent(self, stations):
        fixed = self.cfg.extent_values()
        if fixed is not None:
            return fixed
        lons = [e.lon for e in self.events]
        lats = [e.lat for e in self.events]
        if self.cfg.stations_in_extent and stations:
            lons += [c[0] for c in stations.values()]
            lats += [c[1] for c in stations.values()]
        m = self.cfg.margin
        lon0, lon1, lat0, lat1 = min(lons) - m, max(lons) + m, min(lats) - m, max(lats) + m
        # a minimum size, for a single event or a very tight cluster
        if lon1 - lon0 < 0.2:
            c = (lon0 + lon1) / 2
            lon0, lon1 = c - 0.1, c + 0.1
        if lat1 - lat0 < 0.2:
            c = (lat0 + lat1) / 2
            lat0, lat1 = c - 0.1, c + 0.1
        return [max(lon0, -180.0), min(lon1, 180.0), max(lat0, -90.0), min(lat1, 90.0)]

    def _add_basemap(self, extent, basemap, static=False):
        """static: GEBCO fetched once as an image (for animations, instead of tiles requested at every draw)."""
        if basemap == "gebco":
            if self._add_wms(extent, static=static):
                return "gebco"
            log.warning("GEBCO not available: simple land / sea map instead")
        if self._add_natural_earth():
            return "simple"
        log.warning("Natural Earth not available (offline and not cached): only the sea colour is drawn. "
                    "Run once with internet access so cartopy caches it.")
        self.ax.set_facecolor(self.cfg.sea_color)
        return "none"

    def _add_wms(self, extent, static=False) -> bool:
        cfg = self.cfg
        try:
            from owslib.wms import WebMapService
        except ImportError:
            log.warning("owslib is not installed (pip install owslib): GEBCO cannot be used")
            return False
        try:
            wms = WebMapService(cfg.wms_url, version="1.1.1", timeout=cfg.wms_timeout)
            if cfg.wms_layer not in wms.contents:
                log.warning(f"layer {cfg.wms_layer} not offered by {cfg.wms_url} "
                            f"(layers: {', '.join(list(wms.contents)[:10])})")
                return False
            # small request to be sure the service answers with an image before drawing with it
            answer = wms.getmap(layers=[cfg.wms_layer], srs="EPSG:4326",
                                bbox=(extent[0], extent[2], extent[1], extent[3]), size=(64, 64),
                                format="image/png", timeout=cfg.wms_timeout)
            content = answer.read()
            from PIL import Image
            Image.open(io.BytesIO(content)).verify()
            if static:
                import cartopy.crs as ccrs
                self.fig.canvas.draw()
                w_px, h_px = (int(v) for v in self.ax.bbox.size)
                image = wms.getmap(layers=[cfg.wms_layer], srs="EPSG:4326",
                                   bbox=(extent[0], extent[2], extent[1], extent[3]),
                                   size=(max(64, w_px * 2), max(64, h_px * 2)), format="image/png",
                                   timeout=cfg.wms_timeout)
                picture = Image.open(io.BytesIO(image.read())).convert("RGB")
                self.ax.imshow(np.asarray(picture), origin="upper", extent=extent, transform=ccrs.PlateCarree(),
                               zorder=0, interpolation="bilinear")
                self.ax.set_extent(extent, crs=ccrs.PlateCarree())
            else:
                self.ax.add_wms(wms=cfg.wms_url, layers=[cfg.wms_layer], zorder=0)
            log.info(f"basemap: {cfg.wms_layer} from {cfg.wms_url}")
            return True
        except Exception as error:
            log.warning(f"cannot use {cfg.wms_url} ({type(error).__name__}: {error})")
            return False

    def _add_natural_earth(self) -> bool:
        import cartopy.feature as cfeature
        cfg = self.cfg
        try:
            land = cfeature.NaturalEarthFeature("physical", "land", cfg.resolution, facecolor=cfg.land_color,
                                                edgecolor="none")
            next(iter(land.geometries()))  # forces the download or the cache read now, not when saving
        except Exception as error:
            log.warning(f"Natural Earth land {cfg.resolution}: {type(error).__name__}: {error}")
            return False
        self.ax.set_facecolor(cfg.sea_color)
        self.ax.add_feature(land, zorder=0)
        extras = []
        if cfg.coastline:
            extras.append(("coastline", cfeature.NaturalEarthFeature(
                "physical", "coastline", cfg.resolution, facecolor="none", edgecolor="k"), 0.5))
        if cfg.borders:
            extras.append(("borders", cfeature.NaturalEarthFeature(
                "cultural", "admin_0_boundary_lines_land", cfg.resolution, facecolor="none", edgecolor="0.35"), 0.6))
        for name, feature, lw in extras:
            try:
                next(iter(feature.geometries()))
                self.ax.add_feature(feature, linewidth=lw, linestyle="-" if name == "coastline" else "--",
                                    zorder=1)
            except Exception as error:
                log.warning(f"Natural Earth {name} not available ({type(error).__name__}), not drawn")
        log.info(f"basemap: Natural Earth {cfg.resolution} land / sea")
        return True

    def _sizes(self):
        mags = np.array([e.mag if e.mag is not None else self.cfg.default_magnitude for e in self.events], float)
        n_default = sum(e.mag is None for e in self.events)
        if n_default:
            log.info(f"{n_default} events without magnitude drawn as M{self.cfg.default_magnitude:g}")
        return self.cfg.size_scale * np.exp(1.2 * mags)

    def _color_values(self):
        if self.cfg.color_by == "time":
            return np.array([mdates.date2num(e.time.datetime) for e in self.events]), "Origin time"
        return np.array([e.depth for e in self.events]), "Depth (km)"

    def _depth_limits(self, depth):
        lo = self.cfg.depth_min if self.cfg.depth_min is not None else min(0.0, float(np.min(depth)))
        hi = self.cfg.depth_max if self.cfg.depth_max is not None else float(np.max(depth))
        pad = max(1.0, 0.05 * (hi - lo))
        return lo - (pad if lo < 0 else 0.0), hi + pad

    def _plot_stations(self, stations):
        import cartopy.crs as ccrs
        cfg = self.cfg
        names = list(stations)
        x = [stations[n][0] for n in names]
        y = [stations[n][1] for n in names]
        self.ax.scatter(x, y, s=cfg.station_size, marker="^", color=cfg.station_color, edgecolors="white",
                        alpha=0.8, transform=ccrs.PlateCarree(), zorder=9)
        if cfg.station_names:
            self._station_labels = []
            geodetic = ccrs.PlateCarree()._as_mpl_transform(self.ax)
            text_transform = offset_copy(geodetic, fig=self.fig, units="dots", x=-12)
            for name, xi, yi in zip(names, x, y):
                label = self.ax.text(xi, yi, name, verticalalignment="center", horizontalalignment="right",
                                     transform=text_transform, fontsize=7, zorder=10, clip_on=True,
                                     bbox=dict(facecolor="sandybrown", alpha=0.5, boxstyle="round", linewidth=0))
                self._station_labels.append((label, xi, yi))
        self.n_stations = len(names)
        log.info(f"{len(names)} stations plotted")

    def _gridlines(self, bottom_labels=None):
        import cartopy.crs as ccrs
        gl = self.ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
                               linestyle="--")
        gl.right_labels = False
        if bottom_labels is None:
            bottom_labels = not self.cfg.cross_sections  # the longitude section below has the longitude axis
        gl.bottom_labels = bottom_labels

    # ---- focal mechanisms -----------------------------------------------------
    def _chosen_mechanisms(self, info: _EventInfo):
        mode = self.cfg.mechanisms
        if mode == "none":
            return []
        mti, foc = info.mechanisms("MTI"), info.mechanisms("FOCMEC")
        if mode == "mti":
            return mti[:1]
        if mode == "focmec":
            return foc[:1]
        if mode == "both":
            return mti[:1] + foc[:1]
        pref = info.event.preferred_focal_mechanism()
        if pref is not None:
            return [pref]
        return (mti or foc)[:1]

    @staticmethod
    def _beach_input(fm):
        """Tensor (mrr, mtt, mpp, mrt, mrp, mtp) for MTI when available, else strike / dip / rake of plane 1."""
        mt = fm.moment_tensor
        if mt is not None and mt.tensor is not None:
            t = mt.tensor
            comps = [t.m_rr, t.m_tt, t.m_pp, t.m_rt, t.m_rp, t.m_tp]
            if None not in comps:
                return comps
        if fm.nodal_planes is not None and fm.nodal_planes.nodal_plane_1 is not None:
            p = fm.nodal_planes.nodal_plane_1
            if None not in (p.strike, p.dip, p.rake):
                return [p.strike, p.dip, p.rake]
        return None

    def _mechanism_items(self):
        cfg = self.cfg
        items = []
        for info in self.events:
            for fm in self._chosen_mechanisms(info):
                kind = mechanism_kind(fm)
                if kind in ("MTI", "FOCMEC") and self._beach_input(fm) is not None:
                    items.append((info, fm, kind))
        if len(items) > cfg.max_mechanisms:
            log.info(f"{len(items)} focal mechanisms, plotting the {cfg.max_mechanisms} largest events "
                     f"(max_mechanisms)")
            items.sort(key=lambda it: -(it[0].mag if it[0].mag is not None else -9))
            items = items[:cfg.max_mechanisms]
        return items

    def _plot_mechanisms(self, items, positions, width):
        from obspy.imaging.beachball import beach
        cfg = self.cfg
        for (info, fm, kind), (x, y) in zip(items, positions):
            color = cfg.mti_color if kind == "MTI" else cfg.focmec_color
            values = self._beach_input(fm)
            try:
                ball = beach(values, xy=(x, y), width=width, facecolor=color, linewidth=0.8, alpha=0.9, zorder=8)
            except Exception:
                p = fm.nodal_planes.nodal_plane_1 if fm.nodal_planes else None
                if p is None:
                    log.warning(f"beachball of {info.time} cannot be drawn")
                    continue
                ball = beach([p.strike, p.dip, p.rake], xy=(x, y), width=width, facecolor=color, linewidth=0.8,
                             alpha=0.9, zorder=8)
            if (x, y) != (info.lon, info.lat):
                self.ax.plot([info.lon, x], [info.lat, y], color="0.25", linewidth=0.7, zorder=7)
            self.ax.add_collection(ball)
            if cfg.beach_label != "none":
                text = info.time.strftime("%Y-%m-%d") if cfg.beach_label == "date" else \
                    (f"{info.mag_type or 'M'} {info.mag:.1f}" if info.mag is not None else "")
                self.ax.text(x, y - 0.6 * width, text, ha="center", va="top", fontsize=6, zorder=8)
            self.n_mechanisms[kind] += 1
        if items:
            log.info(f"focal mechanisms plotted: {self.n_mechanisms['MTI']} MTI, {self.n_mechanisms['FOCMEC']} FOCMEC")

    def _beach_positions(self, items, extent, width):
        """Beachball centres: on the epicentre, on a ring around the cluster, or next to the epicentre."""
        if not items:
            return []
        if self.cfg.layout == "epicenter":
            return [(info.lon, info.lat) for info, _, _ in items]
        if self.cfg.layout == "ring":
            return self._ring_positions(items, width)
        cx = float(np.mean([e.lon for e in self.events]))
        cy = float(np.mean([e.lat for e in self.events]))
        lon0, lon1, lat0, lat1 = extent
        half = width / 2
        placed = []
        for info, _, _ in items:
            base = math.atan2(info.lat - cy, info.lon - cx) if (info.lon, info.lat) != (cx, cy) else math.pi / 4
            spot = None
            for ring in range(1, 9):
                radius = width * (0.4 + 1.1 * ring)
                for step in range(12):
                    angle = base + (math.pi / 6) * ((step + 1) // 2) * (1 if step % 2 == 0 else -1)
                    x, y = info.lon + radius * math.cos(angle), info.lat + radius * math.sin(angle)
                    if not (lon0 + half <= x <= lon1 - half and lat0 + half <= y <= lat1 - half):
                        continue
                    if all(math.hypot(x - px, y - py) >= width * 1.05 for px, py in placed) and \
                            all(math.hypot(x - sx, y - sy) >= half * 1.6 for sx, sy in self._obstacles):
                        spot = (x, y)
                        break
                if spot:
                    break
            if spot is None:  # map too crowded: on the epicentre
                spot = (info.lon, info.lat)
            placed.append(spot)
        return placed

    def _ring_positions(self, items, width):
        """
        Beachballs on a circle around the cluster, each at the bearing of its event from the cluster centre,
        spread along the circle so they do not overlap (callout layout, keeps the epicentres visible).
        """
        lon = np.array([e.lon for e in self.events])
        lat = np.array([e.lat for e in self.events])
        cx, cy = float(np.mean(lon)), float(np.mean(lat))
        radius = float(np.percentile(np.hypot(lon - cx, lat - cy), 90)) + 0.9 * width
        n = len(items)
        min_sep = 1.15 * width
        if n * min_sep > 2 * math.pi * radius:  # not enough room: larger ring
            radius = n * min_sep / (2 * math.pi)
        sep = min_sep / radius  # minimum angular separation
        angles = []
        for k, (info, _, _) in enumerate(items):
            dx, dy = info.lon - cx, info.lat - cy
            angles.append(math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-9 else 2 * math.pi * k / n)
        a = np.array(angles, dtype=float)
        for _ in range(2000):  # relax: push apart neighbours (on the circle) closer than sep
            a = np.mod(a, 2 * math.pi)
            order = np.argsort(a, kind="stable")
            moved = False
            for rank in range(n if n > 1 else 0):
                i, j = order[rank], order[(rank + 1) % n]
                gap = a[j] - a[i] if rank < n - 1 else a[j] + 2 * math.pi - a[i]
                if gap < sep - 1e-9:
                    push = (sep - gap) / 2 + 1e-6
                    a[i] -= push
                    a[j] += push
                    moved = True
            if not moved:
                break
        return [(cx + radius * math.cos(v), cy + radius * math.sin(v)) for v in a]

    # ---- legends / title ------------------------------------------------------
    def _legends(self, scatter, in_corner):
        cfg = self.cfg
        handles, labels = [], []
        if cfg.magnitude_legend:
            mags = [e.mag for e in self.events if e.mag is not None]
            if mags:
                func = lambda s: np.log(np.asarray(s) / cfg.size_scale) / 1.2  # inverse of the marker size
                h, lab = scatter.legend_elements(prop="sizes", num=min(5, max(2, len(set(np.round(mags, 1))))),
                                                 fmt="M {x:.1f}", func=func, color="0.6",
                                                 markeredgecolor="black")
                if not h:  # a single magnitude: legend_elements gives nothing
                    mag = mags[0]
                    h = [Line2D([], [], marker="o", linestyle="none", color="0.6", markeredgecolor="black",
                                markersize=math.sqrt(cfg.size_scale * math.exp(1.2 * mag)))]
                    lab = [f"M {mag:.1f}"]
                handles += h
                labels += lab
        for kind, color in (("MTI", cfg.mti_color), ("FOCMEC", cfg.focmec_color)):
            if self.n_mechanisms[kind]:
                handles.append(Patch(facecolor=color, edgecolor="black",
                                     label="Moment tensor" if kind == "MTI" else "First polarity"))
                labels.append(handles[-1].get_label())
        if self.n_stations:
            handles.append(Line2D([], [], marker="^", linestyle="none", color=cfg.station_color,
                                  markeredgecolor="white", markersize=8))
            labels.append("Station")
        if not handles:
            return None
        if in_corner:  # below the latitude section, placed by _layout_panels()
            return self.fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.8, 0.2), fontsize=8,
                                   frameon=True, title="Magnitude" if cfg.magnitude_legend else None,
                                   title_fontsize=8)
        self.ax.legend(handles, labels, loc="lower right", fontsize=8, framealpha=0.85,
                       title="Magnitude" if cfg.magnitude_legend else None, title_fontsize=8)
        return None

    def _title(self):
        if self.cfg.title:
            return self.cfg.title
        t0, t1 = self.events[0].time, self.events[-1].time
        span = t0.strftime("%Y-%m-%d") if t0.date == t1.date else \
            f"{t0.strftime('%Y-%m-%d')} to {t1.strftime('%Y-%m-%d')}"
        n = len(self.events)
        return f"{n} event{'s' if n != 1 else ''}, {span}"


def plot_map(quakeml: str, config: Optional[str] = None, inventory: Optional[str] = None,
             output: Optional[str] = None, show: bool = False, save_catalog: Optional[str] = None) -> SeismicMap:
    """Read everything, draw the map, save it (output) and / or show it. Used by ``surfquake plotmap``."""
    cfg = MapConfig.from_file(config)
    catalog = load_catalog(quakeml)
    inv = read_inventory(inventory) if inventory else None
    if output and not show:
        matplotlib.use("Agg")
    sm = SeismicMap(catalog, cfg, inventory=inv)
    if save_catalog:
        sm.filtered_catalog().write(save_catalog, format="QUAKEML")
        log.info(f"filtered catalog ({len(sm.events)} events) written to {save_catalog}")
    sm.plot()
    if output:
        sm.save(output)
    if show:
        plt.show()
    return sm

