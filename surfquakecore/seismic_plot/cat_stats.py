# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: cat_stats.py
# Program: surfQuake
# Date: December 2026
# Purpose: Temporal evolution of the seismicity of a QuakeML catalog (figure and video)
# Author: Roberto Cabieces
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------

"""
Time evolution of a catalog (``surfquake cat_stats``).

Figure, four panels sharing the time axis:

a) events per time bin and cumulative number
b) magnitude of each event and cumulative seismic moment
c) depth against time (colour = depth, size = magnitude)
d) b-value (Aki-Utsu, with Shi & Bolt error) and magnitude of completeness Mc, in a sliding window of events

Video (optional, ``--video file.mp4|gif``): the map of plotmap where each event flashes when it occurs and fades
with its age, with a clock and the cumulative number below.

The options are in an ini file (``surfquake make_config -c stats_config``): [Filter] and [Map] are the same as in
map_config.ini (the map is used by the video), [Stats] and [Video] are specific.
"""

import logging
import math
import os
from dataclasses import dataclass, fields
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from obspy import Inventory, read_inventory
from obspy.core.event import Catalog

from surfquakecore.seismic_plot.plot_map import (MapConfig, SeismicMap, _EventInfo, _bool, _float_or_none,
                                                 filter_catalog, load_catalog)
from surfquakecore.utils.manage_catalog import get_extra, mechanism_kind

log = logging.getLogger("surfquake.cat_stats")

_BINS = {"1h": "1h", "6h": "6h", "12h": "12h", "1d": "1D", "1w": "1W", "1m": "1MS", "1y": "1YS"}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass
class StatsConfig:
    """[Stats] and [Video] options of stats_config.ini, with their defaults."""
    # [Stats]
    bin: str = "auto"
    magnitude: str = "preferred"
    moment: str = "auto"
    highlight_mag: Optional[float] = None
    bvalue: bool = True
    window: int = 150
    step: int = 10
    mc_method: str = "maxc"
    mc: Optional[float] = None
    mc_correction: float = 0.2
    mag_bin: float = 0.1
    min_events_above_mc: int = 50
    cmap: str = "rainbow_r"
    size_scale: float = 0.5
    title: Optional[str] = None
    width: float = 12.0
    height: float = 12.0
    dpi: int = 300
    # [Video]
    duration: float = 15.0
    fps: int = 10
    fade: Optional[float] = None
    flash: float = 2.5
    video_dpi: int = 120
    video_size_scale: float = 3.0
    video_width: float = 9.0
    video_height: Optional[float] = None

    _SECTIONS = {
        "Stats": ["bin", "magnitude", "moment", "highlight_mag", "bvalue", "window", "step", "mc_method", "mc",
                  "mc_correction", "mag_bin", "min_events_above_mc", "cmap", "size_scale", "title", "width",
                  "height", "dpi"],
        "Video": ["duration", "fps", "fade", "flash", "video_size_scale", "video_dpi", "video_width",
                  "video_height"],
    }
    _CHOICES = {"magnitude": ("preferred", "ml", "mw"), "moment": ("auto", "mw", "off"),
                "mc_method": ("maxc", "fixed")}

    @classmethod
    def from_file(cls, path: Optional[str]) -> "StatsConfig":
        cfg = cls()
        if path is None:
            return cfg
        import configparser
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str
        parser.read(path)
        types = {f.name: str(f.type) for f in fields(cls)}
        for section in cls._SECTIONS:
            if not parser.has_section(section):
                continue
            for key, raw in parser.items(section):
                if key not in cls._SECTIONS[section]:
                    log.warning(f"stats config: unknown key '{key}' in [{section}] ignored")
                    continue
                kind = types[key]
                if raw.strip() == "" and "Optional" not in kind:
                    continue
                try:
                    if "Optional[float]" in kind:
                        value = _float_or_none(raw)
                    elif "Optional[str]" in kind:
                        value = raw.strip() or None
                    elif "bool" in kind:
                        value = _bool(raw)
                    elif "int" in kind:
                        value = int(float(raw))
                    elif "float" in kind:
                        value = float(raw)
                    else:
                        value = raw.strip()
                except ValueError as error:
                    raise ValueError(f"stats config [{section}] {key} = {raw}: {error}")
                setattr(cfg, key, value)
        cfg.validate()
        return cfg

    def validate(self):
        for key, choices in self._CHOICES.items():
            value = str(getattr(self, key)).lower()
            if value not in choices:
                raise ValueError(f"{key} = {getattr(self, key)}: use one of {', '.join(choices)}")
            setattr(self, key, value)
        self.bin = str(self.bin).strip().lower()
        if self.bin != "auto" and self.bin not in _BINS:
            raise ValueError(f"bin = {self.bin}: use auto or one of {', '.join(_BINS)}")
        if self.mc_method == "fixed" and self.mc is None:
            raise ValueError("mc_method = fixed needs a value in mc")
        if self.window < 20 or self.step < 1:
            raise ValueError("window must be >= 20 events and step >= 1")
        if self.duration <= 0 or self.fps < 1:
            raise ValueError("duration must be > 0 s and fps >= 1")


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def moment_from_magnitude(mw):
    """Hanks & Kanamori (1979), N m."""
    return 10.0 ** (1.5 * np.asarray(mw, dtype=float) + 9.1)


def mc_maxc(mags, mag_bin=0.1, correction=0.2):
    """Magnitude of completeness by maximum curvature (Wiemer & Wyss 2000) + correction."""
    mags = np.asarray(mags, dtype=float)
    edges = np.arange(np.floor(mags.min() / mag_bin) * mag_bin, mags.max() + 2 * mag_bin, mag_bin)
    hist, edges = np.histogram(mags, bins=edges)
    return float(edges[int(np.argmax(hist))] + correction)


def b_value(mags, mc, mag_bin=0.1):
    """
    Maximum-likelihood b-value (Aki 1965, with Utsu's bin correction) and its error (Shi & Bolt 1982).
    :return: b, error, number of events >= mc (b and error are NaN if there are fewer than 2)
    """
    m = np.asarray(mags, dtype=float)
    m = m[m >= mc - 1e-9]
    n = m.size
    if n < 2 or m.mean() - (mc - mag_bin / 2) <= 0:
        return math.nan, math.nan, n
    b = math.log10(math.e) / (m.mean() - (mc - mag_bin / 2))
    error = 2.3 * b ** 2 * math.sqrt(np.sum((m - m.mean()) ** 2) / (n * (n - 1)))
    return b, error, n


# ---------------------------------------------------------------------------
# catalog table
# ---------------------------------------------------------------------------
def _magnitude(info: _EventInfo, which: str):
    if which == "preferred":
        return info.mag
    target = "ml" if which == "ml" else "mw"
    for m in info.event.magnitudes:
        if m.mag is not None and (m.magnitude_type or "").lower() == target:
            return float(m.mag)
    return None


def _moment(info: _EventInfo, mode: str):
    """:return: (moment N m or None, source)."""
    if mode == "off":
        return None, None
    for fm in info.event.focal_mechanisms:
        if mechanism_kind(fm) == "MTI" and fm.moment_tensor is not None and fm.moment_tensor.scalar_moment:
            return float(fm.moment_tensor.scalar_moment), "MTI"
    mo = get_extra(info.event, "source_Mo")
    if mo is not None and math.isfinite(mo) and mo > 0:
        return float(mo), "source"
    mw = _magnitude(info, "mw")
    if mw is not None:
        return float(moment_from_magnitude(mw)), "Mw"
    if mode == "auto" and info.mag is not None:
        return float(moment_from_magnitude(info.mag)), "other magnitude"
    return None, None


def catalog_table(events: List[_EventInfo], scfg: StatsConfig) -> pd.DataFrame:
    rows = []
    for e in events:
        mo, mo_from = _moment(e, scfg.moment)
        rows.append(dict(time=pd.Timestamp(e.time.datetime), lat=e.lat, lon=e.lon, depth=e.depth,
                         mag=_magnitude(e, scfg.magnitude), moment=mo, moment_from=mo_from))
    df = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------
class CatalogStats:
    """
    Usage:
        cfg, scfg = MapConfig.from_file(path, other_sections=("Stats", "Video")), StatsConfig.from_file(path)
        cs = CatalogStats(load_catalog("catalog.xml"), scfg, map_config=cfg)
        cs.plot(); cs.save("stats.png")
        cs.video("evolution.mp4", inventory=inv)
    """

    def __init__(self, catalog: Catalog, config: Optional[StatsConfig] = None,
                 map_config: Optional[MapConfig] = None):
        self.cfg = config or StatsConfig()
        self.cfg.validate()
        self.map_cfg = map_config or MapConfig()
        self.catalog = catalog
        self.events, rejected = filter_catalog(catalog, self.map_cfg)
        log.info(f"{len(catalog)} events in the catalog, {len(self.events)} after filtering")
        for reason, count in rejected.items():
            log.info(f"  {count} events left out by {reason}")
        if not self.events:
            raise ValueError("no event left: check the catalog and the [Filter] options")
        self.df = catalog_table(self.events, self.cfg)
        n_mag = int(self.df.mag.notna().sum())
        if n_mag < len(self.df):
            log.info(f"{len(self.df) - n_mag} events without {self.cfg.magnitude} magnitude: "
                     f"left out of the magnitude, moment and b-value panels")
        if self.cfg.moment != "off":
            sources = self.df.moment_from.value_counts().to_dict()
            log.info("seismic moment from: " + ", ".join(f"{k} {v}" for k, v in sources.items()))
            if "other magnitude" in sources:
                log.warning(f"{sources['other magnitude']} moments computed from a magnitude that is not Mw "
                            f"(Hanks-Kanamori applied anyway); use moment = mw to leave them out")
        self.fig = None
        self.bvalues = None

    # ---- helpers -------------------------------------------------------------
    def _bin_rule(self):
        if self.cfg.bin != "auto":
            return _BINS[self.cfg.bin]
        span = (self.df.time.iloc[-1] - self.df.time.iloc[0]).total_seconds() / 86400
        for limit, rule in ((3, "1h"), (120, "1D"), (3 * 365, "1W"), (20 * 365, "1MS")):
            if span <= limit:
                return rule
        return "1YS"

    def _sizes(self, mags):
        m = np.where(np.isnan(mags), np.nanmin(mags) if np.isfinite(mags).any() else 1.0, mags)
        return self.cfg.size_scale * 8 * np.exp(0.9 * m)

    def sliding_bvalues(self) -> pd.DataFrame:
        """b-value, error, Mc and n in windows of `window` events moved by `step` events (time = window median)."""
        cfg = self.cfg
        d = self.df[self.df.mag.notna()].reset_index(drop=True)
        rows = []
        for i in range(0, max(0, len(d) - cfg.window) + 1, cfg.step):
            w = d.iloc[i:i + cfg.window]
            if len(w) < cfg.window:
                break
            mc = cfg.mc if cfg.mc_method == "fixed" else mc_maxc(w.mag.values, cfg.mag_bin, cfg.mc_correction)
            b, err, n = b_value(w.mag.values, mc, cfg.mag_bin)
            if n < cfg.min_events_above_mc:
                continue
            rows.append(dict(time=w.time.iloc[len(w) // 2], start=w.time.iloc[0], end=w.time.iloc[-1],
                             b=b, error=err, mc=mc, n=n))
        self.bvalues = pd.DataFrame(rows)
        return self.bvalues

    # ---- figure --------------------------------------------------------------
    def plot(self):
        cfg, df = self.cfg, self.df
        n_panels = 4 if cfg.bvalue else 3
        self.fig, axs = plt.subplots(n_panels, 1, figsize=(cfg.width, cfg.height), sharex=True,
                                     gridspec_kw=dict(hspace=0.12))
        mags = df.mag.values.astype(float)
        has_mag = np.isfinite(mags)
        sizes = self._sizes(mags)

        # a) rate + cumulative
        ax = axs[0]
        rule = self._bin_rule()
        counts = pd.Series(1, index=df.time).resample(rule).sum()
        widths = np.diff(np.r_[mdates.date2num(counts.index), mdates.date2num(counts.index[-1] +
                                                                              pd.tseries.frequencies.to_offset(rule))])
        ax.bar(counts.index, counts.values, width=widths * 0.9, align="edge", color="0.6", edgecolor="0.35",
               linewidth=0.3)
        label = {"1h": "hour", "6h": "6 h", "12h": "12 h", "1D": "day", "1W": "week", "1MS": "month",
                 "1YS": "year"}[rule]
        ax.set_ylabel(f"Events / {label}")
        ax2 = ax.twinx()
        ax2.plot(df.time, np.arange(1, len(df) + 1), color="#c0392b", lw=1.8)
        ax2.set_ylabel("Cumulative number", color="#c0392b")
        ax2.tick_params(axis="y", colors="#c0392b")
        ax2.set_ylim(bottom=0)
        ax.set_title(f"a) Events per {label} and cumulative number", loc="left", fontsize=10)

        # b) magnitude + cumulative moment
        ax = axs[1]
        if has_mag.any():
            base = np.nanmin(mags) - 0.3
            ax.vlines(df.time[has_mag], base, mags[has_mag], color="0.45", lw=0.6)
            ax.scatter(df.time[has_mag], mags[has_mag], s=sizes[has_mag], c="0.45", edgecolors="k",
                       linewidths=0.3, zorder=3)
            ax.set_ylim(bottom=base)
        else:
            ax.text(0.5, 0.5, "no magnitudes", transform=ax.transAxes, ha="center", color="0.4")
        ax.set_ylabel(f"Magnitude ({'preferred' if cfg.magnitude == 'preferred' else cfg.magnitude.upper()})")
        title = "b) Magnitude"
        if cfg.moment != "off" and df.moment.notna().any():
            ax2 = ax.twinx()
            mo = df.moment.fillna(0.0).values
            ax2.step(df.time, np.cumsum(mo), where="post", color="#1f4e9c", lw=1.8)
            ax2.set_ylabel("Cumulative moment (N·m)", color="#1f4e9c")
            ax2.tick_params(axis="y", colors="#1f4e9c")
            ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax2.set_ylim(bottom=0)
            title += " and cumulative seismic moment"
        ax.set_title(title, loc="left", fontsize=10)

        # c) depth
        ax = axs[2]
        order = np.argsort(-sizes)
        sc = ax.scatter(df.time.values[order], df.depth.values[order], s=sizes[order], c=df.depth.values[order],
                        cmap=cfg.cmap, edgecolors="k", linewidths=0.25)
        ax.invert_yaxis()
        ax.set_ylabel("Depth (km)")
        ax.set_title("c) Depth (colour = depth, size = magnitude)", loc="left", fontsize=10)
        cax = ax.inset_axes([1.01, 0.0, 0.012, 1.0])
        self.fig.colorbar(sc, cax=cax).set_label("Depth (km)")

        # d) b-value + Mc
        if cfg.bvalue:
            ax = axs[3]
            bv = self.sliding_bvalues()
            mc_text = f"Mc fixed {cfg.mc:g}" if cfg.mc_method == "fixed" else \
                f"Mc max. curvature + {cfg.mc_correction:g}"
            if len(bv):
                ax.plot(bv.time, bv.b, color="#1f4e9c", lw=1.8)
                ax.fill_between(bv.time, bv.b - bv.error, bv.b + bv.error, color="#1f4e9c", alpha=0.2, lw=0)
                ax.set_ylabel("b-value", color="#1f4e9c")
                ax.tick_params(axis="y", colors="#1f4e9c")
                ax2 = ax.twinx()
                ax2.step(bv.time, bv.mc, where="mid", color="#e67e22", lw=1.2, ls="--")
                pad = max(0.3, (bv.mc.max() - bv.mc.min()) * 0.5)
                ax2.set_ylim(bv.mc.min() - pad, bv.mc.max() + pad)  # Mc changes in bins of mag_bin
                ax2.set_ylabel("Mc", color="#e67e22")
                ax2.tick_params(axis="y", colors="#e67e22")
                # whole catalog, for reference
                m_all = df.mag.dropna().values
                mc_all = cfg.mc if cfg.mc_method == "fixed" else mc_maxc(m_all, cfg.mag_bin, cfg.mc_correction)
                b_all, e_all, n_all = b_value(m_all, mc_all, cfg.mag_bin)
                ax.axhline(b_all, color="#1f4e9c", lw=0.8, ls=":")
                ax.text(0.005, 0.95, f"whole catalog: b = {b_all:.2f} ± {e_all:.2f}, Mc = {mc_all:.1f}, "
                                     f"N = {n_all}", transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
            else:
                n_mag = int(has_mag.sum())
                ax.text(0.5, 0.5, f"not enough events for a b-value ({n_mag} with magnitude, window "
                                  f"{cfg.window}, at least {cfg.min_events_above_mc} above Mc)",
                        transform=ax.transAxes, ha="center", va="center", color="0.4")
                ax.set_yticks([])
                log.warning("b-value: not enough events for one window")
            ax.set_title(f"d) b-value (Aki–Utsu ± Shi & Bolt) and Mc ({mc_text}), window {cfg.window} events, "
                         f"step {cfg.step}", loc="left", fontsize=10)

        # common: large events, grid, dates
        if cfg.highlight_mag is not None and has_mag.any():
            big = df[df.mag >= cfg.highlight_mag]
            for k, (_, row) in enumerate(big.iterrows()):
                for a in axs:
                    a.axvline(row.time, color="k", lw=0.8, alpha=0.45, zorder=0)
                axs[0].annotate(f"M{row.mag:.1f}", (mdates.date2num(row.time), 1.0),
                                xycoords=("data", "axes fraction"), xytext=(2, -10 - 11 * (k % 3)),
                                textcoords="offset points", fontsize=8,
                                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=0.5))
        for a in axs:
            a.grid(alpha=0.3)
        locator = mdates.AutoDateLocator()
        axs[-1].xaxis.set_major_locator(locator)
        axs[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        self.fig.suptitle(cfg.title or self._title(), y=0.93, fontsize=13)
        return self.fig

    def _title(self):
        t0, t1 = self.df.time.iloc[0], self.df.time.iloc[-1]
        n = len(self.df)
        return f"{n} event{'s' if n != 1 else ''}, {t0:%Y-%m-%d} to {t1:%Y-%m-%d}"

    def save(self, path: str):
        if self.fig is None:
            self.plot()
        self.fig.savefig(path, dpi=self.cfg.dpi, bbox_inches="tight")
        log.info(f"figure saved to {path}")
        if self.bvalues is not None and len(self.bvalues):
            csv = os.path.splitext(path)[0] + "_bvalues.csv"
            self.bvalues.to_csv(csv, index=False, float_format="%.4f")
            log.info(f"b-value series written to {csv}")
        return path

    # ---- video -----------------------------------------------------------------
    def video(self, path: str, inventory: Optional[Inventory] = None):
        """
        Map animation: each event flashes when it occurs and fades to grey with its age (half-life 'fade',
        default 1/20 of the time span). mp4 needs ffmpeg; without it a gif is written instead.
        """
        import cartopy.crs as ccrs
        from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers

        cfg, df = self.cfg, self.df
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".mp4", ".gif"):
            raise ValueError(f"video file must end in .mp4 or .gif: {path}")
        if ext == ".mp4" and not writers.is_available("ffmpeg"):
            path = os.path.splitext(path)[0] + ".gif"
            ext = ".gif"
            log.warning(f"ffmpeg not found: writing a gif instead ({path})")

        # map: same extent, basemap and stations as plotmap
        sm = SeismicMap(self.catalog, self.map_cfg, inventory=inventory)
        stations = sm._stations()
        extent = sm._extent(stations)
        # figure height from the map shape (+ room for title, labels and the cumulative strip)
        map_w = cfg.video_width - 1.9
        aspect = (extent[3] - extent[2]) / (extent[1] - extent[0])
        height = cfg.video_height or min(max(map_w * aspect + 3.2, 4.8), 2.2 * cfg.video_width)
        fig = plt.figure(figsize=(cfg.video_width, height))
        ax = fig.add_axes([0.9 / cfg.video_width, 2.15 / height, map_w / cfg.video_width, 1 - 3.05 / height],
                          projection=ccrs.PlateCarree())
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        sm.fig, sm.ax = fig, ax
        sm._obstacles, sm._station_labels = [], []
        basemap = sm._add_basemap(extent, self.map_cfg.basemap, static=True)
        log.info(f"video basemap: {basemap}")
        if stations:
            sm._plot_stations(stations)
        if self.map_cfg.gridlines:
            sm._gridlines(bottom_labels=True)

        # cumulative strip
        fig.canvas.draw()
        pos = ax.get_position()  # map box after its aspect is applied
        axc = fig.add_axes([pos.x0, 0.45 / height, pos.width, 1.0 / height])
        axc.plot(df.time, np.arange(1, len(df) + 1), color="0.65", lw=1.4)
        progress, = axc.plot([], [], color="#c0392b", lw=2.0)
        cursor = axc.axvline(df.time.iloc[0], color="#c0392b", lw=1.5)
        axc.set_ylabel("Cumulative\nnumber")
        axc.grid(alpha=0.3)
        locator = mdates.AutoDateLocator()
        axc.xaxis.set_major_locator(locator)
        axc.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        cmap = plt.get_cmap(self.map_cfg.cmap)
        dmin, dmax = df.depth.min(), df.depth.max()
        norm = plt.Normalize(dmin, dmax if dmax > dmin else dmin + 1)
        cax = fig.add_axes([pos.x1 + 0.12 / cfg.video_width, pos.y0, 0.16 / cfg.video_width, pos.height])
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax).set_label("Depth (km)")

        mags = df.mag.values.astype(float)
        mags = np.where(np.isfinite(mags), mags, self.map_cfg.default_magnitude)
        base_size = cfg.video_size_scale * np.exp(1.2 * mags)
        t_days = ((df.time - df.time.iloc[0]).dt.total_seconds() / 86400).values
        span = max(t_days[-1], 1e-3)
        n_frames = max(2, int(round(cfg.duration * cfg.fps)))
        frame_step = span / (n_frames - 1)
        fade = cfg.fade if cfg.fade is not None else span / 20.0
        lon, lat, depth_colors = df.lon.values, df.lat.values, cmap(norm(df.depth.values))
        grey = np.array([0.55, 0.55, 0.55, 1.0])
        sc = ax.scatter([], [], transform=ccrs.PlateCarree(), zorder=4)
        clock = ax.text(0.02, 0.97, "", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top",
                        zorder=11, bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        fig.suptitle(cfg.title or self._title(), fontsize=12, y=1 - 0.15 / height)

        def draw(k):
            now = k * frame_step
            seen = t_days <= now + 1e-9
            age = now - t_days[seen]
            alive = 0.5 ** (age / fade) if fade > 0 else np.zeros(age.size)
            colors = depth_colors[seen] * alive[:, None] + grey * (1 - alive[:, None])
            colors[:, 3] = 0.3 + 0.7 * alive
            new = age < frame_step
            sc.set_offsets(np.c_[lon[seen], lat[seen]] if seen.any() else np.empty((0, 2)))
            sc.set_sizes(base_size[seen] * np.where(new, cfg.flash, 1.0))
            sc.set_facecolors(colors)
            sc.set_edgecolors(np.where(new[:, None], [[0, 0, 0, 1.0]], [[0, 0, 0, 0.2]]))
            sc.set_linewidths(np.where(new, 0.9, 0.3))
            t = df.time.iloc[0] + pd.Timedelta(days=float(now))
            clock.set_text(f"{t:%Y-%m-%d %H:%M}   {int(seen.sum())} events")
            cursor.set_xdata([t, t])
            progress.set_data(df.time[seen], np.arange(1, int(seen.sum()) + 1))
            return sc, clock, cursor, progress

        anim = FuncAnimation(fig, draw, frames=n_frames, blit=False)
        writer = FFMpegWriter(fps=cfg.fps, bitrate=2400) if ext == ".mp4" else PillowWriter(fps=cfg.fps)
        log.info(f"rendering {n_frames} frames ({cfg.duration:g} s at {cfg.fps} fps, "
                 f"{frame_step * 24:.2f} h per frame, fade half-life {fade:.2f} days)")
        anim.save(path, writer=writer, dpi=cfg.video_dpi)
        plt.close(fig)
        log.info(f"video saved to {path}")
        return path


def cat_stats(quakeml: str, config: Optional[str] = None, output: Optional[str] = None,
              video: Optional[str] = None, inventory: Optional[str] = None, show: bool = False) -> CatalogStats:
    """Used by ``surfquake cat_stats``."""
    map_cfg = MapConfig.from_file(config, other_sections=tuple(StatsConfig._SECTIONS))
    cfg = StatsConfig.from_file(config)
    if (output or video) and not show:
        matplotlib.use("Agg")
    cs = CatalogStats(load_catalog(quakeml), cfg, map_config=map_cfg)
    cs.plot()
    if output:
        cs.save(output)
    if video:
        cs.video(video, inventory=read_inventory(inventory) if inventory else None)
    if show:
        plt.show()
    return cs
