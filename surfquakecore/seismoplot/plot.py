#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
# Filename: plot.py
# Program: surfQuake & ISP
# Date: May 2025
# Purpose: Plotting tools for processing
# Author: Roberto Cabieces, Thiago C. Junqueira & Cristina Palacios
# Email: rcabdia@roa.es
"""

import math
import os
import time
from collections import defaultdict
from datetime import timedelta, datetime
from typing import Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import ScalarFormatter, FuncFormatter, Formatter
from obspy import UTCDateTime, Stream
from obspy.core.trace import Trace
import matplotlib as mplt
import matplotlib.dates as mdt
import numpy as np
from obspy.signal.polarization import flinn
from surfquakecore.arrayanalysis import array_analysis
from surfquakecore.data_processing.spectral_tools import SpectrumTool
from surfquakecore.data_processing.wavelet import ConvolveWaveletScipy
from surfquakecore.seismoplot.crosshair import MultiAxesCrosshair, CROSSHAIR_MODES
from surfquakecore.seismoplot.fast_plot import FastLine
from surfquakecore.seismoplot.plot_command_prompt import PlotCommandPrompt
from surfquakecore.seismoplot.spanselector import ExtendSpanSelector
from surfquakecore.utils.obspy_utils import MseedUtil
from matplotlib.backend_bases import MouseButton, key_press_handler
PSEUDO_MODES = ("music", "ev")


class DayTimeFormatter(Formatter):
    """
    Time-axis formatter for matplotlib dates.

    Tick labels show HH:MM:SS (or HH:MM:SS.t). The date (YYYY-MM-DD) is added
    under the first tick and under every tick where the day changes, so plots
    spanning several days stay readable. Works with zoom and pan.
    The cursor read-out (status bar) shows the full date and time.
    """

    def __init__(self, tenths=True):
        self.tenths = tenths

    def _round(self, x):
        # round to the nearest shown unit (0.1 s or 1 s)
        return mdt.num2date(x) + timedelta(milliseconds=50 if self.tenths else 500)

    def _time(self, d):
        return f"{d:%H:%M:%S}.{d.microsecond // 100000}" if self.tenths else f"{d:%H:%M:%S}"

    def __call__(self, x, pos=None):
        d = self._round(x)
        return f"{d:%Y-%m-%d} {self._time(d)}"

    def format_ticks(self, values):
        labels = []
        prev_day = None
        for x in values:
            d = self._round(x)
            label = self._time(d)
            if d.date() != prev_day:
                label += f"\n{d:%Y-%m-%d}"
            prev_day = d.date()
            labels.append(label)
        return labels
# Choose the best backend before importing pyplot,
# more Options: TkAgg, MacOSX, Qt5Agg, QtAgg, WebAgg, Agg

class PlotProj:
    def __init__(self, stream,
                 plot_config: Optional[dict] = None, **kwargs):

        """
        Parameters
        ----------
        stream : Stream or list of Traces
        plot_config : dict, optional
            Dictionary of plotting preferences.
        """
        self.available_modes = ["standard", "overlay", "record"]
        self._pick_archive = []  # picks of traces removed from trace_list (see trace_list setter)
        self._pick_layout = None  # column layout / event separators of the imported pick file
        self._event_color_n = 0  # next event colour
        self._pick_order = {}  # pick key -> row number in the imported file (kept when writing)
        self._hidden_events = []  # imported events outside the time window: not drawn, written back
        self._hidden_free = []  # imported picks (no event) outside the time window: idem
        self.trace_list = list(stream)
        self.inventory = kwargs.pop("inventory", None)
        self.__selector = {}  # Use single underscore to avoid name mangling
        self.__selected_ax_index = 0
        self.current_page = 0  # to track which subplot page is currently shown
        # Default plotting configuration
        self.plot_config = {
            "traces_per_fig": 6,
            "sort_by": False,  # options: distance, backazimuth, None
            "vspace": 0.05,
            "title_fontsize": 9,
            "show_legend": True,
            "plot_type": "standard",  #'record' for record section and overlay for all traces at the same plot
            "record_option": "dates",
            "scale_factor": 1,
            "sharey": False,
            "show_arrivals": False,
            "show_info_picks": False,
            "pick_output_file": "./picks.csv",
            "auto_load_pick_file": False,
            "pick_start": None,  # auto-loaded picks: only from this time (None = start of the traces)
            "pick_end": None,  # ... and up to this time (None = end of the traces)
            "show_crosshair": "single",
            "show_help": True,
            "plot_output_path": None,  # <-- NEW: folder to auto-save figures; None = disabled
            "show_plot": True,  # <-- NEW: set False for headless/batch saving
            "format_save": "png",
            "fast": False,  # QDP-style min/max decimated plotting
            "fast_points": 1000,
            "back2future": False,
            "cf_mode": "both",  # characteristic functions: seismogram + CF ('alone': only CFs)
            "backend": "TkAgg"}


        self.available_types = ['standard', 'record', 'overlay']
        self.enable_command_prompt = kwargs.pop("interactive", False)

        # Override defaults with user config if provided
        if plot_config:
            self.plot_config.update(plot_config)

        # Characteristic functions (cf_mode):
        #   alone: only the CFs are plotted, commands act on them (as before)
        #   both : seismograms (left y-axis) + CFs (right y-axis) in the standard plot,
        #          commands act on the seismograms; overlay / record show only the CFs.
        #          'background' = the seismograms before the first CF step.
        self.cf_traces = None
        self._cf_axes = []
        background = kwargs.pop("background", None)
        cf_mode = str(self.plot_config.get("cf_mode", "both")).lower()
        if cf_mode not in ("alone", "both"):
            print(f"[WARNING] cf_mode '{cf_mode}' not recognized (alone|both), using 'alone'")
            cf_mode = "alone"
        self.plot_config["cf_mode"] = cf_mode
        if cf_mode == "both" and background is not None and len(background) > 0:
            self.cf_traces = list(self.trace_list)  # the CFs, kept as computed
            self.trace_list = [tr for tr in background]  # the seismograms: what commands act on

        # NEW: pristine backup only if requested (copy can be slow for large datasets)
        if self.plot_config.get("back2future", False):
            self.original_traces = [tr.copy() for tr in self.trace_list]
        else:
            self.original_traces = None

        if self.plot_config["show_help"]:
            self._print_help_table()

        self.picks = {}
        self.current_pick = None
        self.pick_lines = {}
        self.events = []  # events imported from a multi-event pick file (dicts)
        self.event_artists = []  # event lines + labels currently drawn
        self._pick_event = {}  # (trace_id, round(timestamp, 3)) -> index in self.events
        self.fig = None
        self.axs = None
        self.pick_type = "P"
        self.prompt_active = False
        self._prompt_open = False  # True while the command prompt runs: seismogram window locked
        self._frozen_redraw = False  # True while the prompt redraws the plot (no picking, no blocking)
        self.show_mode = True  # prompt commands redraw the plot (False: e.g. while a macro runs)
        self._redraw_pending = False  # traces changed while show_mode was off
        self._lock_state = None  # what _lock_window changed, restored by _unlock_window
        self.utc_start = None
        self.utc_end = None
        self._last_click_info = None  # stores (ax, xdata) after 'e' press
        self._hover = None  # (trace_id, line, label, pick_time) when hovering a pick
        self._hover_tol_px = 8  # pixel tolerance for hover hit testing
        self._tf_views = []  # spectrogram / CWT windows that show and edit picks

        # Keys that must not be changed from the plot config
        self._RC_BLACKLIST = {"backend", "interactive"}
        self._rc = {}

        # SurfQuakeCore default style. Any key in plot_config['rcparams'] overrides these.
        self.DEFAULT_RCPARAMS = {
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.direction": "in",
            "xtick.minor.visible": True,
            "lines.linewidth": 0.5,
            "legend.fontsize": 9,
            "font.family": "serif",
            "font.weight": "bold",
        }

    def _get_rcparams(self) -> dict:
        """Validated Matplotlib rcParams taken from plot_config['rcparams']."""
        user = self.plot_config.get("rcparams") or {}
        if not isinstance(user, dict):
            print("[WARNING] 'rcparams' must be a dictionary, ignored")
            user = {}
        raw = {**self.DEFAULT_RCPARAMS, **user}  # user values win over the defaults

        valid = {}
        for key, value in raw.items():
            if key in self._RC_BLACKLIST:
                print(f"[WARNING] rcParam '{key}' cannot be set from the plot config, ignored")
                continue
            try:
                valid[key] = mplt.rcParams.validate[key](value)
            except KeyError:
                print(f"[WARNING] Unknown Matplotlib rcParam '{key}', ignored")
            except (ValueError, TypeError) as e:
                print(f"[WARNING] Invalid value for rcParam '{key}': {value!r} ({e}), ignored")
        return valid

    def _add_date_box(self, ax, starttime, endtime=None):
        """
        Date box in the upper-left corner of ax (same style as the spectrogram):
        JD / year and the start date-time. If endtime falls on another day,
        the end JD and date-time are added below.
        Disabled with plot_config['show_date'] = False.
        """
        if not self.plot_config.get("show_date", True):
            return
        lines = [f"JD {starttime.julday} / {starttime.year}",
                 starttime.strftime("%Y-%m-%d %H:%M:%S")]
        if endtime is not None and (endtime.year, endtime.julday) != (starttime.year, starttime.julday):
            lines += [f"to JD {endtime.julday} / {endtime.year}",
                      endtime.strftime("%Y-%m-%d %H:%M:%S")]
        box = ax.annotate("\n".join(lines), xy=(0, 1), xycoords="axes fraction",
                          xytext=(4, -4), textcoords="offset points",  # fixed distance to the corner
                          fontsize=8, va="top", ha="left", zorder=5, annotation_clip=False,
                          bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray", alpha=0.5))
        box._surfq_corner = True  # font size adapted to the subplot size in _apply_layout

    @staticmethod
    def _adapt_to_size(fig):
        """
        Things that depend on the size of the figure on screen:
          - number of time ticks (labels never overlap in a narrow window)
          - font size of the corner labels (trace id, date box) in small subplots
        """
        w_in, h_in = fig.get_size_inches()
        for ax in fig.axes:
            pos = ax.get_position()
            if isinstance(ax.xaxis.get_major_formatter(), DayTimeFormatter):
                # a label 'HH:MM:SS.t' needs ~1.4 in; the date line goes below it
                n_ticks = max(3, int(pos.width * w_in / 1.4))
                ax.xaxis.set_major_locator(mdt.AutoDateLocator(minticks=3, maxticks=n_ticks))
            h_pt = pos.height * h_in * 72
            fs = 6 if h_pt < 55 else 7 if h_pt < 85 else 8
            for txt in ax.texts:
                if getattr(txt, "_surfq_corner", False):
                    txt.set_fontsize(fs)

    @staticmethod
    def _apply_layout(fig, hspace=None):
        """
        tight_layout (room for tick labels, the date line under the ticks, titles...)
        and then the vertical space between subplots requested in the config.
        Ticks and corner labels are adapted to the size. Run again on every
        window resize, so labels are never cut, crowded or displaced.
        """
        if fig is None:
            return
        for _ in range(2):  # 2nd pass: the axes size after the first layout is the real one
            PlotProj._adapt_to_size(fig)
            try:
                fig.tight_layout()
            except Exception:
                pass
            if hspace is not None:
                fig.subplots_adjust(hspace=hspace)

    def _keep_layout_on_resize(self, fig, hspace=None):
        fig.canvas.mpl_connect("resize_event", lambda event: self._apply_layout(fig, hspace))

    def _add_trace_label(self, ax, text):
        """
        Trace identification (id, distance, back-azimuth) pinned to the upper-right
        corner at a fixed offset in points, so it never moves when the figure is resized.
        """
        label = ax.annotate(text, xy=(1, 1), xycoords="axes fraction",
                            xytext=(-4, -4), textcoords="offset points",
                            fontsize=8, va="top", ha="right", zorder=6, annotation_clip=False,
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))
        label._surfq_corner = True

    def make_abs(self, path: Optional[str]) -> Optional[str]:
        return os.path.abspath(os.path.expanduser(path)) if path else None

    def _unique_figure_path(self, out_dir, kind, page, format_save, traces):
        """
        Path of an auto-saved figure, named after the start time of the plotted data:
            sqProject[_<kind>]_page<NNN>_<YYYYmmdd-HHMMSS>.<format>
        so each event or time span gets its own name. If the file already exists,
        _1, _2, ... is appended, so figures are never overwritten.
        """
        try:
            t0 = min(tr.stats.starttime for tr in traces)
            stamp = t0.strftime("%Y%m%d-%H%M%S")
        except (ValueError, AttributeError):  # no traces: fall back to the clock
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        prefix = f"sqProject_{kind}" if kind else "sqProject"
        base_name = f"{prefix}_page{page:03d}_{stamp}"
        out_file = os.path.join(out_dir, f"{base_name}.{format_save}")
        counter = 1
        while os.path.exists(out_file):
            out_file = os.path.join(out_dir, f"{base_name}_{counter}.{format_save}")
            counter += 1
        return out_file

    def _crosshair_mode(self):
        """Crosshair mode from plot_config['show_crosshair'], or None if disabled.
        Accepts false/true (true = single) or single|vertical|horizontal|all."""
        value = self.plot_config.get("show_crosshair", False)
        if value is True:
            return "single"
        if not value:
            return None
        if isinstance(value, str):
            v = value.strip().lower()
            if v in ("false", "no", "off", "none"):
                return None
            if v in ("true", "yes", "on"):
                return "single"
            if v in CROSSHAIR_MODES:
                return v
        print(f"[WARNING] show_crosshair '{value}' not recognized "
              f"(use false or {', '.join(CROSSHAIR_MODES)}), using 'single'")
        return "single"

    def _print_help_table(self):
        """Print available keyboard commands in a table format."""

        commands = [
            ("KEY", "ACTION"),
            ("---", "------"),
            ("n", "Next page"),
            ("b", "Previous page"),
            ("w", "Add reference time"),
            ("p", "Remove last reference"),
            ("c", "Clear all picks"),
            ("e", "Manual pick (interactive input)"),
            ("1–6", "Quick picks (P/S + polarity)"),
            ("d / Del", "Delete pick under cursor"),
            ("v", "Open command prompt"),
            ("u", "Set start time at cursor"),
            ("i", "Set end time at cursor"),
            ("Right-click drag", "Select time window"),
            ("Double left-click", "Add pick"),
            ("ESC / Enter", "Exit current mode"),
        ]

        print("\n" + "=" * 55)
        print("Plot Interaction Help")
        print("=" * 55)

        for key, desc in commands:
            print(f"{key:<15} | {desc}")

        print("=" * 55 + "\n")

    def _print_fk_help(self):

        commands = [
            ("KEY", "ACTION"),
            ("---", "------"),
            ("1", "Conventional FK"),
            ("2", "Capon"),
            ("3", "Multitaper Coherence"),
            ("4", "Music for 1 signal"),
            ("5", "Music for 2 signals"),
            ("6", "Music for 3 signals"),
        ]

        print("\n" + "=" * 55)
        print("Plot Interaction Help, hold mouse over power pannel at any time.\n Press key '1-6' to select a method, "
              "then press the key 'e' to run the process")
        print("=" * 55)

        for key, desc in commands:
            print(f"{key:<15} | {desc}")

        print("=" * 55 + "\n")
    # ==================================================================
    #  PICKS NEVER GET LOST WHEN THE TRACE LIST CHANGES
    # ==================================================================
    @property
    def trace_list(self):
        return self._trace_list

    @trace_list.setter
    def trace_list(self, traces):
        """
        Every replacement of the trace list (cut, rotate, concat, b2f...) goes through
        here. Picks of traces that are not in the new list are kept in an archive
        (with their event) and written to the pick file anyway; when a trace of that
        station comes back (e.g. 'b2f'), its picks are attached to it again.
        """
        old = getattr(self, "_trace_list", None)
        self._trace_list = list(traces) if traces is not None else []
        if old:
            self._sync_pick_archive(old, self._trace_list)

    @staticmethod
    def _pick_key(station, entry):
        """Identity of a pick independent of the trace that holds it."""
        return (station, str(entry.get("phase", "?")).upper(), round(float(entry.get("time", 0.0)), 3))

    def _live_pick_keys(self, traces=None):
        keys = set()
        for tr in (self._trace_list if traces is None else traces):
            for entry in getattr(tr.stats, "picks", []) or []:
                if entry.get("time") is not None:
                    keys.add(self._pick_key(tr.stats.station, entry))
        return keys

    def _sync_pick_archive(self, old, new):
        archive = getattr(self, "_pick_archive", None)
        if archive is None:
            archive = self._pick_archive = []
        live = self._live_pick_keys(new)
        archived = {self._pick_key(a["station"], a["entry"]) for a in archive}

        # 1) picks that are not in the new list -> archive
        n_new, newly = 0, set()
        for tr in old:
            for entry in getattr(tr.stats, "picks", []) or []:
                if entry.get("time") is None:
                    continue
                key = self._pick_key(tr.stats.station, entry)
                if key in live or key in archived:
                    continue
                archive.append({"id": tr.id, "station": tr.stats.station,
                                "channel": tr.stats.channel, "entry": dict(entry)})
                archived.add(key)
                newly.add(key)
                n_new += 1

        # 2) archived picks whose trace (or station) is back -> attach again
        by_id = {tr.id: tr for tr in new}
        keep, n_back = [], 0
        for a in archive:
            key = self._pick_key(a["station"], a["entry"])
            if key in live:
                continue  # already on a trace: nothing to keep
            target = by_id.get(a["id"])
            if target is not None and not (target.stats.starttime - 1.0 <= UTCDateTime(a["entry"]["time"])
                                           <= target.stats.endtime + 1.0):
                target = None  # the trace is back but not this time window (e.g. cut)
            if target is None and not any(tr.stats.station == a["station"] and tr.stats.channel == a["channel"]
                                          for tr in new):
                # channel renamed (rotate) or merged: same station, component chosen by phase
                target = self._match_trace(a["station"], a["channel"], a["entry"].get("phase", "?"),
                                           traces=new, fallback=False, time=a["entry"]["time"])
            if target is None:
                keep.append(a)
                continue
            targets = [target]
            if a["entry"].get("station_pick"):  # S pick without component: all horizontals again
                targets = self._station_pick_targets(a["station"], "?", a["entry"].get("phase", "?"),
                                                     a["entry"]["time"], traces=new)[0] or [target]
            for target in targets:
                if not hasattr(target.stats, "picks"):
                    target.stats.picks = []
                target.stats.picks.append(dict(a["entry"]))
            live.add(key)
            if key in newly:  # moved from one trace to another in this same change
                n_new -= 1
            else:
                n_back += 1
        self._pick_archive = keep
        if n_new or n_back:
            msg = []
            if n_new:
                msg.append(f"{n_new} pick(s) of traces no longer shown kept aside (still saved in the pick file)")
            if n_back:
                msg.append(f"{n_back} pick(s) attached again to their traces")
            print("[INFO] " + "; ".join(msg) + ".")

    def _set_output_target(self, path: str, fmt: str):
        self.plot_config["pick_output_file"] = path
        self.plot_config["pick_output_format"] = fmt  # "NLLOC_OBS" or "ISP_TABLE"
        print(f"[INFO] Output target set → {fmt}: {path}")

    def _get_geodetic_info(self, trace: Trace) -> Tuple[float, float]:
        """
        Returns distance (km) and back-azimuth from trace header.
        """
        try:
            return trace.stats.geodetic['geodetic'][0], trace.stats.geodetic['geodetic'][2]
        except Exception:
            return float('inf'), float('inf')

    def plot(self, page=0):
        backend = "Agg" if not self.plot_config.get("show_plot", True) else self.plot_config["backend"]
        result = self.cf_traces if self.cf_traces else None  # cf_mode both: the output stays the CFs
        mplt.use(backend)

        self._rc = self._get_rcparams()
        plot_type = self.plot_config.get("plot_type", "standard")

        with mplt.rc_context(self._rc):
            if plot_type == "standard" and not self.plot_config.get("show_plot", True):
                # Batch mode: save every page automatically, no interaction needed
                traces_per_fig = self.plot_config["traces_per_fig"]
                n_pages = -(-len(self.trace_list) // traces_per_fig)  # ceil division
                for p in range(n_pages):
                    self.current_page = p
                    self._plot_standard_traces(page=p)
                return result or self.trace_list

            self.current_page = page
            if plot_type == "record":
                self._plot_record_section()
            elif plot_type == "overlay":
                self._plot_overlay_traces()
            elif plot_type == "standard":
                self._plot_standard_traces(page=page)

        return result or self.trace_list

    def _plot_standard_traces(self, page):
        plt.close(self.fig)

        formatter_pow = ScalarFormatter(useMathText=True)
        formatter_pow.set_powerlimits((0, 0))  # Force scientific notation

        if not self.trace_list:
            print("No traces to plot.")
            return

        sort_mode = self.plot_config.get("sort_by")  # also used for the trace labels
        sub_traces = self._page_traces(page)
        if sub_traces is None:
            print("[INFO] No more traces to display.")
            return
        self.displayed_traces = sub_traces

        max_traces = max(3, min(8, 2 * len(sub_traces)))
        self.fig, self.axs = plt.subplots(
            len(sub_traces), 1, figsize=(12, max_traces),
            sharex=True, sharey=self.plot_config["sharey"])
        # vspace is applied after tight_layout (see _apply_layout): a GridSpec created
        # with its own hspace makes tight_layout ignore the axes

        # Ensure axs is always a list
        if len(sub_traces) == 1:
            self.axs = [self.axs]

        # Connect enter event once
        if not hasattr(self, "_entered_hook"):
            self.fig.canvas.mpl_connect("axes_enter_event", self.__on_enter_axes)
            self._entered_hook = True
        self.__selected_ax_index = 0

        # Crosshair cursor
        # Crosshair cursor
        self.crosshair = None
        mode = self._crosshair_mode()
        if mode and self.plot_config.get("show_plot", True):  # pointless in batch mode
            self.crosshair = MultiAxesCrosshair(self.axs, mode=mode)

        self._setup_pick_interaction()
        self._restore_state()

        use_fast = self.plot_config.get("fast", False)
        #fast_points = self.plot_config.get("fast_points")
        if use_fast:
            fast_points = self.plot_config.get("fast_points", 1000)


        # Plot each trace
        for ax_idx, (ax, tr) in enumerate(zip(self.axs, sub_traces)):

            if sort_mode:
                dist, baz = self._get_geodetic_info(tr)
                label = f"{tr.id} | Dist: {dist:.1f} km | Baz: {baz:.1f}°"
            else:
                label = tr.id

            # One single plotting call per trace
            lw = self._rc.get("lines.linewidth", 0.75)
            cf = self._cf_for(tr) if self.cf_traces else None
            seis_kw = {"alpha": 0.6} if cf is not None else {}  # seismogram in second plane
            if use_fast:
                FastLine(ax, tr, n_points=fast_points, linewidth=lw, label=label, **seis_kw)
            else:
                t = tr.times("matplotlib")
                ax.plot(t, tr.data, linewidth=lw, label=label, **seis_kw)
            if cf is not None:
                self._draw_cf(ax, cf, lw, fast_points if use_fast else None)

            # --- Plot theoretical arrivals and origin time if present ---
            arrivals = tr.stats.get("geodetic", {}).get("arrivals", [])
            origin_time = tr.stats.get("geodetic", {}).get("otime", None)

            # Plot origin time
            if self.plot_config["show_arrivals"]:

                if origin_time:
                    ot = UTCDateTime(origin_time)
                    ax.axvline(ot.matplotlib_date, color="blue", linestyle="-", linewidth=1.0, alpha=0.7)
                    ax.text(ot.matplotlib_date, ax.get_ylim()[1] * 0.95, "Origin Time", color="blue",
                            fontsize=8, ha="center", va="bottom")

                # Plot arrivals
                for arr in arrivals:
                    phase = arr.get("phase")
                    arr_time = arr.get("time")  # float timestamp
                    if phase and arr_time:
                        arr_dt = UTCDateTime(arr_time)
                        ax.axvline(arr_dt.matplotlib_date, color="green", linestyle="--", linewidth=0.8)
                        ax.text(arr_dt.matplotlib_date, ax.get_ylim()[1] * 0.85, phase, color="green",
                                fontsize=8, rotation=0, ha="center", va="top")

            if self.plot_config["show_legend"] and len(self.axs) <= 9:  # cleaner plot with many subplots
                self._add_trace_label(ax, label)  # upper-right corner, date box in the upper-left

            # Annotate with date (start, and end if the trace reaches another day)
            self._add_date_box(ax, tr.stats.starttime, tr.stats.endtime)

            # Format x-axis
            ax.xaxis_date()
            ax.xaxis.set_major_locator(mdt.AutoDateLocator())
            ax.xaxis.set_major_formatter(DayTimeFormatter(tenths=True))

            # Hide bottom ticks except for last subplot
            if ax_idx < len(self.axs) - 1:
                ax.tick_params(axis='x', which='both', labelbottom=False, bottom=False)
                ax.spines['bottom'].set_visible(False)
            else:
                ax.tick_params(axis='x', which='both', labelbottom=True, bottom=True)
                ax.spines['bottom'].set_visible(True)

            for spine in ['top', 'right']:
                ax.spines[spine].set_visible(False)

            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.yaxis.set_major_formatter(formatter_pow)
            ax.yaxis.get_offset_text().set_visible(True)

        # Set x-limits across all axes (no need to build the full time arrays)
        auto_start = min(tr.stats.starttime.matplotlib_date for tr in sub_traces)
        auto_end = max(tr.stats.endtime.matplotlib_date for tr in sub_traces)

        for ax in self.axs:
            ax.set_xlim(auto_start, auto_end)

        plt.ion()
        self._apply_layout(self.fig, self.plot_config["vspace"])
        self._keep_layout_on_resize(self.fig, self.plot_config["vspace"])

        # --- Auto-save figure---
        out_dir = self.plot_config.get("plot_output_path")
        if out_dir:
            out_dir = self.make_abs(out_dir)

        format_save = self.plot_config.get("format_save")
        if out_dir and os.path.isdir(out_dir):
            out_file = self._unique_figure_path(out_dir, None, page, format_save, sub_traces)
            try:
                self.fig.savefig(out_file, dpi=self._rc.get("savefig.dpi", 150))
                print(f"[INFO] Figure saved to {out_file}")
            except Exception as e:
                print(f"[ERROR] Failed to save figure: {e}")

        ####

        if self.plot_config.get("auto_load_pick_file", False):
            pick_file = self.plot_config.get("pick_output_file", "./picks.csv")
            bounds = {}
            for key, name in (("pick_start", "start"), ("pick_end", "end")):
                value = self.plot_config.get(key)
                if value in (None, "", "none", "None", "null"):
                    continue
                try:
                    bounds[name] = UTCDateTime(value)  # ISO string or a YAML date
                except Exception:
                    print(f"[WARN] {key} = {value!r} is not a valid time, ignored "
                          f"(e.g. 2024-01-03T10:00:00)")
            if "start" in bounds and "end" in bounds and bounds["end"] <= bounds["start"]:
                print("[WARN] pick_end must be after pick_start: both ignored")
                bounds = {}
            self.import_nlloc_obs(pick_file, **bounds)

        ### Automatic saving plot
        if not self.plot_config.get("show_plot", True):
            plt.close(self.fig)
            return

        if self._frozen_redraw:  # redrawn from the command prompt: it stays open
            self._register_span_selector()  # ready for picking mode ('p'), disabled while locked
            self._show_frozen(self.fig)
            return

        if self.enable_command_prompt:
            plt.show(block=False)
            self.fig.canvas.draw_idle()
            plt.pause(0.25)
            print("\n" + "=" * 55)
            print(" Command Line Interface Activated")
            print("=" * 55)
            print("[INFO] Type 'help' to see command line options or 'p' return to picking mode")

            while True:
                result = self._run_prompt()
                if result == "p":
                    self.enable_command_prompt = False
                    self._register_span_selector()
                    plt.show(block=True)
                    break
                elif result == "exit":
                    break
                elif result == "replot":  # processing command: redraw (and reopen the prompt)
                    self.plot(page=self.current_page)
                    break
        else:
            self._register_span_selector()
            plt.show(block=True)

    # ==================================================================
    #  CHARACTERISTIC FUNCTIONS WITH THE SEISMOGRAMS (cf_mode: both)
    # ==================================================================
    CF_COLOR = "tab:orange"

    def _cf_for(self, tr):
        """CF of a seismogram (same id, else same station + component, else same station),
        cut to the seismogram time span. None if there is none."""
        if not self.cf_traces:
            return None
        sta, comp = tr.stats.station, tr.stats.channel[-1:]
        candidates = ([c for c in self.cf_traces if c.id == tr.id]
                      or [c for c in self.cf_traces if c.stats.station == sta and c.stats.channel[-1:] == comp]
                      or [c for c in self.cf_traces if c.stats.station == sta])
        for c in candidates:
            if c.stats.endtime > tr.stats.starttime and c.stats.starttime < tr.stats.endtime:
                cut = c.slice(tr.stats.starttime, tr.stats.endtime)  # same time span as the seismogram
                if cut.stats.npts > 1:
                    return cut
        return None

    def _draw_cf(self, ax, cf, lw, fast_points=None):
        """CF on a right y-axis. The CF axis is put below the seismogram axis, so picks,
        hover, crosshair and selections keep working on the seismogram."""
        ax2 = ax.twinx()
        ax2.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)  # the CF axis behind must be visible
        if fast_points is not None:
            FastLine(ax2, cf, n_points=fast_points, linewidth=lw, color=self.CF_COLOR)
        else:
            ax2.plot(cf.times("matplotlib"), cf.data, linewidth=lw, color=self.CF_COLOR)
        ax2.tick_params(axis="y", colors=self.CF_COLOR, labelsize=self._rc.get("ytick.labelsize", 7))
        ax2.set_ylabel("CF", color=self.CF_COLOR, fontsize=7)
        self._cf_axes.append(ax2)

    def _cf_or_traces(self):
        """Traces for overlay / record section: only the CFs in cf_mode both."""
        return list(self.cf_traces) if self.cf_traces else self.trace_list

    def _plot_record_section(self):

        plt.close(self.fig)

        cfg = self.plot_config
        traces = self._cf_or_traces()
        phase_curves = defaultdict(list)
        N_traces = len(traces)

        # record_option: "dates" (default) | "seconds" | "egf"
        record_option = cfg.get("record_option", "dates")

        # Collect arrival times grouped by phase — solo para modo "dates"
        if record_option == "dates":
            for tr in traces:
                dist = tr.stats.get("geodetic", {}).get("geodetic", [None])[0]
                arrivals = tr.stats.get("geodetic", {}).get("arrivals", [])
                seen_phases = set()
                for arr in arrivals:
                    phase = arr.get("phase")
                    arr_time = arr.get("time")
                    if (
                            phase and phase not in seen_phases
                            and dist is not None
                            and isinstance(arr_time, float)
                    ):
                        phase_curves[phase].append((mdt.date2num(UTCDateTime(arr_time).datetime), dist))
                        seen_phases.add(phase)

        # Sort by distance
        traces.sort(key=lambda tr: self._get_geodetic_info(tr)[0])
        distances = [self._get_geodetic_info(tr)[0] for tr in traces]
        if not all(np.isfinite(d) for d in distances):
            # No geodetic info (e.g. cross-correlations): one row per trace
            distances = list(range(len(traces)))
        scale = cfg.get("scale_factor", 1.0)

        fig, ax = plt.subplots(figsize=(12, 8))
        self.fig = fig
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)

        for tr, dist in zip(traces, distances):
            # Normalize trace to its max amplitude
            norm_data = tr.data / np.max(np.abs(tr.data)) if np.max(np.abs(tr.data)) != 0 else tr.data

            if record_option == "dates":
                t = tr.times("matplotlib")

            elif record_option == "seconds":
                # t=0 en el starttime de la traza
                t = tr.times()  # segundos desde starttime, ya es lo que devuelve obspy por defecto

            elif record_option == "egf":
                # t=0 en la muestra central de la traza
                npts = tr.stats.npts
                dt = tr.stats.delta
                half = (npts // 2) * dt  # segundos desde inicio hasta la muestra central
                t = tr.times() - half  # desplaza para que el centro sea 0

            lw = self._rc.get("lines.linewidth", 0.6)
            if N_traces >= 12:
                ax.plot(t, norm_data * scale + dist, color="black", alpha=0.75, linewidth=lw)
            else:
                ax.plot(t, norm_data * scale + dist, alpha=0.75, linewidth=lw, label=tr.id)

        # Fases teóricas — solo en modo "dates"
        if record_option == "dates":
            for phase, points in phase_curves.items():
                if len(points) < 2:
                    continue
                points.sort()
                times, dists = zip(*points)
                ax.plot(times, dists, linestyle='--', linewidth=1.0, alpha=0.6, label=f"{phase}")

        # Línea vertical en t=0 para modo "egf"
        if record_option == "egf":
            ax.axvline(x=0, color="red", linestyle="--", linewidth=1.0, alpha=0.8)

        # Configuración del eje X según modo
        if record_option == "dates":
            ax.set_xlabel("Time (UTC)")
            ax.xaxis_date()
            ax.xaxis.set_major_formatter(DayTimeFormatter(tenths=False))
            min_time = min(tr.stats.starttime for tr in traces)
            max_time = max(tr.stats.endtime for tr in traces)
            ax.set_xlim(mdt.date2num(min_time.datetime), mdt.date2num(max_time.datetime))

        elif record_option == "seconds":
            ax.set_xlabel("Time (s)")
            max_dur = max(tr.stats.npts * tr.stats.delta for tr in traces)
            ax.set_xlim(0, max_dur)

        elif record_option == "egf":
            ax.set_xlabel("Lag time (s)")
            max_half = max((tr.stats.npts // 2) * tr.stats.delta for tr in traces)
            ax.set_xlim(-max_half, max_half)

        ax.set_ylabel("Distance (km)")
        ax.set_title("Record Section")

        # Date box (not for egf: lag times have no absolute date)
        if record_option in ("dates", "seconds"):
            self._add_date_box(ax, min(tr.stats.starttime for tr in traces),
                               max(tr.stats.endtime for tr in traces))

        if cfg["show_legend"]:
            ax.legend(loc="upper right", fontsize=self._rc.get("legend.fontsize", 6))

        self._apply_layout(self.fig)
        self._keep_layout_on_resize(self.fig)

        # --- Auto-save figure ---
        out_dir = self.plot_config.get("plot_output_path")
        if out_dir:
            out_dir = self.make_abs(out_dir)
        format_save = self.plot_config.get("format_save")
        if out_dir and os.path.isdir(out_dir):
            out_file = self._unique_figure_path(out_dir, "record", self.current_page, format_save,
                                                self.trace_list)
            try:
                self.fig.savefig(out_file, dpi=self._rc.get("savefig.dpi", 150))
                print(f"[INFO] Figure saved to {out_file}")
            except Exception as e:
                print(f"[ERROR] Failed to save figure: {e}")

        if not self.plot_config.get("show_plot", True):
            plt.close(self.fig)
            return

        if self._frozen_redraw:  # redrawn from the command prompt: it stays open
            self._show_frozen(self.fig)
            return

        if self.enable_command_prompt:
            plt.show(block=False)
            self.fig.canvas.draw_idle()
            plt.pause(0.5)
            print("\n" + "=" * 55)
            print(" Command Line Interface Activated")
            print("=" * 55)
            print("[INFO] Type 'help' to see command line options or 'p' return to picking mode")
            result = self._run_prompt()
            if result == "p":
                self.enable_command_prompt = False
                plt.show(block=True)
            elif result == "replot":
                self.plot(page=self.current_page)
        else:
            plt.show(block=True)

    def _plot_overlay_traces(self):
        traces = self._cf_or_traces()

        if len(traces) == 0:
            print("No traces to plot.")
            return

        plt.close(self.fig)
        fig, ax = plt.subplots(figsize=(12, 8))
        self.fig = fig  # current figure: the command prompt can lock it
        n = len(traces)
        lw = self._rc.get("lines.linewidth", 0.8)
        for tr in traces:
            t = tr.times("matplotlib")
            if n > 12:
                ax.plot(t, tr.data, color="black", linewidth=lw, alpha=0.7)
            else:
                ax.plot(t, tr.data, linewidth=lw, alpha=0.7, label=tr.id)

        # X axis from the earliest start to the latest end of all traces
        x_min = min(tr.stats.starttime.matplotlib_date for tr in traces)
        x_max = max(tr.stats.endtime.matplotlib_date for tr in traces)
        ax.set_xlim(x_min, x_max)

        ax.set_xlabel("Time (UTC)")
        ax.set_ylabel("Amplitude")
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(DayTimeFormatter(tenths=False))
        ax.set_title("Overlay of All Traces")
        self._add_date_box(ax, min(tr.stats.starttime for tr in traces),
                           max(tr.stats.endtime for tr in traces))

        if self.plot_config["show_legend"] or n <= 12:
            ax.legend(loc="upper right", fontsize=self._rc.get("legend.fontsize", 6))

        self._apply_layout(fig)
        self._keep_layout_on_resize(fig)

        # --- Auto-save figure ---
        out_dir = self.plot_config.get("plot_output_path")
        if out_dir:
            out_dir = self.make_abs(out_dir)
        format_save = self.plot_config.get("format_save")
        if out_dir and os.path.isdir(out_dir):
            out_file = self._unique_figure_path(out_dir, "overlay", self.current_page, format_save,
                                                self.trace_list)
            try:
                fig.savefig(out_file, dpi=150)
                print(f"[INFO] Figure saved to {out_file}")
            except Exception as e:
                print(f"[ERROR] Failed to save figure: {e}")

        if not self.plot_config.get("show_plot", True):
            plt.close(fig)
            return

        if self._frozen_redraw:  # redrawn from the command prompt: it stays open
            self._show_frozen(fig)
            return

        plt.show(block=True)

    # ==================================================================
    #  LOCK THE SEISMOGRAM WINDOW WHILE THE COMMAND PROMPT IS RUNNING
    # ==================================================================
    def _run_prompt(self):
        """
        Run the command prompt with the seismogram window locked: keys (also
        Matplotlib's own, e.g. 'q' close, 's' save), double-click picks and
        right-click selections are ignored until the prompt returns, so a second
        prompt can never be opened by accident (e.g. pressing 'v' again).
        Zoom/pan with the toolbar buttons and the crosshair still work.
        """
        if self._prompt_open:  # never two prompts at once
            return "next"
        self._lock_window()
        try:
            while True:
                result = PlotCommandPrompt(self).run()
                if result != "replot":
                    if self._redraw_pending and result != "exit":
                        # leaving the prompt (e.g. picking mode): show the current traces
                        self._redraw_pending = False
                        self._unlock_window(keep_prompt_open=True)
                        self._redraw_frozen()
                    return result  # 'p' (picking mode), 'exit', ...
                # A processing command (filter, cut, rotate, n/b pages...) changed the
                # traces: redraw them and stay in the prompt, with the new plot locked.
                if self._refresh_from_prompt():
                    print("[INFO] Plot updated. The command prompt is still active "
                          "('p' to return to picking mode).")
                else:
                    print("[INFO] Traces updated, plot not redrawn (show_mode off; "
                          "'show_mode on' to see them).")
        finally:
            self._unlock_window()

    def _page_traces(self, page):
        """Traces of a page of the standard plot (sorted as configured), None if the page is empty."""
        traces = self.trace_list.copy()
        sort_mode = self.plot_config.get("sort_by")
        if sort_mode == 'distance':
            traces.sort(key=lambda tr: self._get_geodetic_info(tr)[0])
        elif sort_mode == 'backazimuth':
            traces.sort(key=lambda tr: self._get_geodetic_info(tr)[1])

        traces_per_fig = self.plot_config["traces_per_fig"]
        i = page * traces_per_fig
        if i >= len(traces):
            return None
        return traces[i:i + traces_per_fig]

    def _refresh_from_prompt(self, force=False):
        """
        Redraw the plot while the command prompt goes on (window stays locked).
        Used between prompt commands and between the commands of a macro.

        With show_mode off the plot is not redrawn: the redraw is kept pending
        and only the traces of the current page (displayed_traces) are updated,
        so commands that use them work on the processed traces.
        Returns True if the plot was redrawn.
        """
        self._unlock_window(keep_prompt_open=True)
        if not self.show_mode and not force:
            self._redraw_pending = True
            if self.plot_config.get("plot_type", "standard") == "standard" and self.trace_list:
                page = self._page_traces(self.current_page)
                if page is not None:
                    self.displayed_traces = page
            return False
        self._redraw_pending = False
        self._redraw_frozen()
        self._lock_window()
        return True

    def set_show_mode(self, on):
        """Switch show_mode; True if a redraw is pending and should be done now."""
        self.show_mode = bool(on)
        return self.show_mode and self._redraw_pending

    def _redraw_frozen(self):
        """Redraw the current plot type and page without entering picking mode
        (non-blocking): used while the command prompt stays open."""
        self._frozen_redraw = True
        try:
            self.plot(page=self.current_page)
        finally:
            self._frozen_redraw = False

    def _show_frozen(self, fig):
        """End of a plot method during a prompt redraw: show it and return to the prompt."""
        plt.show(block=False)
        try:
            fig.canvas.draw_idle()
            plt.pause(0.1)
        except Exception:
            pass

    def _lock_window(self):
        self._prompt_open = True
        self._lock_notice_shown = False
        fig = self.fig
        state = {"fig": fig}
        self._lock_state = state
        if fig is None:
            return
        canvas = fig.canvas

        # Matplotlib default keys (q = close, s = save, f = fullscreen, p/o = pan/zoom...)
        manager = getattr(canvas, "manager", None)
        hid = getattr(manager, "key_press_handler_id", None)
        if hid is not None:
            canvas.mpl_disconnect(hid)
            manager.key_press_handler_id = None
            state["manager"] = manager

        # right-click time-window selection
        selector = getattr(self, "_span_selector", None)
        if selector is not None:
            try:
                state["selector_active"] = selector.get_active()
                selector.set_active(False)
            except Exception:
                pass

        # visual cue: warning label, red frame and window title
        state["banner"] = fig.text(
            0.5, 0.995,
            "⚠  PLOT LOCKED: command prompt active in the terminal. "
            "Type your commands there ('p' to return to picking mode)",
            ha="center", va="top", fontsize=9, fontweight="bold", color="white", zorder=100,
            bbox=dict(boxstyle="round,pad=0.35", fc="firebrick", ec="none", alpha=0.9))
        state["edge"] = (fig.patch.get_edgecolor(), fig.patch.get_linewidth())
        fig.patch.set_edgecolor("firebrick")
        fig.patch.set_linewidth(6)
        if manager is not None:
            try:
                state["title"] = manager.get_window_title()
                manager.set_window_title(f"[LOCKED - command prompt active] {state['title']}")
            except Exception:
                pass
        try:
            canvas.draw_idle()
            canvas.flush_events()
        except Exception:
            pass

    def _unlock_window(self, keep_prompt_open=False):
        """Undo _lock_window on the locked figure. keep_prompt_open: the prompt goes
        on (plot being redrawn), so events keep being ignored meanwhile."""
        self._prompt_open = keep_prompt_open
        state, self._lock_state = self._lock_state, None
        if not state or state.get("fig") is None:
            return
        fig = state["fig"]
        if not plt.fignum_exists(fig.number):  # closed by the prompt (replot, cut, filter...)
            return
        canvas = fig.canvas

        manager = state.get("manager")
        if manager is not None and getattr(manager, "key_press_handler_id", None) is None:
            manager.key_press_handler_id = canvas.mpl_connect("key_press_event", key_press_handler)

        selector = getattr(self, "_span_selector", None)
        if selector is not None and state.get("selector_active", True):
            try:
                selector.set_active(True)
            except Exception:
                pass

        banner = state.get("banner")
        if banner is not None:
            try:
                banner.remove()
            except Exception:
                pass

        edgecolor, linewidth = state.get("edge", ("white", 0.0))
        fig.patch.set_edgecolor(edgecolor)
        fig.patch.set_linewidth(linewidth)
        if manager is not None and "title" in state:
            try:
                manager.set_window_title(state["title"])
            except Exception:
                pass
        try:
            canvas.draw_idle()
        except Exception:
            pass

    def _reprompt(self):
        """
        A window callback (FK, spectrogram/CWT picks, locked window...) printed
        while the command prompt waits for input: readline does not redraw its
        line, so show '>> ' again with what the user had already typed.
        """
        if not self._prompt_open:
            return
        try:
            import readline
            typed = readline.get_line_buffer()
        except Exception:
            typed = ""
        print(f"\n>> {typed}", end="", flush=True)

    def _window_locked(self):
        """True (and a one-time hint) when an event arrives while the prompt is running."""
        if not self._prompt_open:
            return False
        if not getattr(self, "_lock_notice_shown", False):
            self._lock_notice_shown = True
            print("\n[INFO] The seismogram window is locked while the command prompt is active. "
                  "Type 'p' to return to picking mode.")
            self._reprompt()
        return True

    def _setup_pick_interaction(self):
        def filtered_doubleclick(event):
            if self._window_locked():
                return
            if event.button == MouseButton.RIGHT:
                return  # allow SpanSelector to use right-click
            if event.dblclick and event.button == MouseButton.LEFT:
                self._on_doubleclick(event)

        self.fig.canvas.mpl_connect('button_press_event', filtered_doubleclick)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        self.info_box = self.fig.text(0.75, 0.8, "", ha='left', va='top', fontsize=9)
        if self.plot_config["show_info_picks"]:
            self._update_info_box()
        self._restore_state()


    def _ask_pick(self, trace, pick_time):
        """
        Ask phase, polarity and (when events are loaded) the event of a new pick.
        Answers: 'P', 'P,U', 'S,D,2' (event #2 of the summary), 'P,U,0' (no event).
        Without event number the pick goes to the event it falls in (automatic).
        """
        hint = "'P,U' or 'Sg'"
        if self.events:
            hint += f"; add ',N' to put it in event N (1-{len(self.events)}), ',0' for none"
        plt.pause(0.01)
        try:
            answer = input(f"Enter pick type and polarity for {trace.id} at "
                           f"{pick_time.strftime('%H:%M:%S')} (e.g., {hint}): ").strip()
        except Exception:
            answer = ""
        parts = [x.strip() for x in answer.split(",")]
        phase = parts[0] if parts and parts[0] else "?"
        polarity = parts[1].upper() if len(parts) > 1 and parts[1] else "?"
        choice = None
        if len(parts) > 2 and parts[2]:
            txt = parts[2].upper().lstrip("E#")
            if txt.isdigit():
                choice = int(txt)
            else:
                print(f"[WARNING] Event '{parts[2]}' not understood, the event is chosen automatically.")
        if polarity not in ['U', 'D', '?']:
            print("[WARNING] Polarity not recognized. Defaulting to '?'.")
            polarity = '?'
        return phase, polarity, choice

    def _assign_event(self, trace, entry, choice=None):
        """
        Put a new pick in an event (entry['event']).
        choice: event number of the summary (1..N), 0 = no event, None = automatic:
        the event whose pick window [first - tol, last + tol] contains the pick
        (nearest event time if several). tol = plot_config['event_pick_tolerance'] (s).
        """
        if not self.events:
            return
        t = UTCDateTime(entry["time"])
        ev = None
        if choice is not None:
            if choice == 0:
                print("[INFO] Pick not assigned to any event (as requested).")
                return
            if 1 <= choice <= len(self.events):
                ev = self.events[choice - 1]
            else:
                print(f"[WARNING] There is no event {choice} (1-{len(self.events)}), chosen automatically.")
        if ev is None:
            tol = float(self.plot_config.get("event_pick_tolerance", 30.0))
            near = [e for e in self.events if e["first"] - tol <= t <= e["last"] + tol]
            if near:
                ev = min(near, key=lambda e: abs(t - e["time"]))
        if ev is None:
            print("[INFO] The pick is outside every event window: not assigned to any event "
                  "(answer 'phase,polarity,N' to force event N).")
            return
        entry["event"] = ev["label"]
        self._pick_event[(trace.id, round(entry["time"], 3))] = self.events.index(ev)
        print(f"[INFO] Pick assigned to {ev['label']}.")

    def _on_doubleclick(self, event):

        """Handle double-clicks to place picks."""

        # Ignore invalid clicks
        #if not event.inaxes not in self.axs:
        #    return

        # Check which subplot was clicked

        ax = event.inaxes
        try:
            tr_idx = next(i for i, a in enumerate(self.axs) if a == ax)
        except StopIteration:
            print("[WARNING] Clicked axis not found.")
            return
        try:
            trace = self.displayed_traces[tr_idx]  # the trace shown in this subplot (page / sort order)
        except Exception:
            trace = self.trace_list[tr_idx]
        pick_time = mdt.num2date(event.xdata).replace(tzinfo=None)

        phase, polarity, event_choice = self._ask_pick(trace, pick_time)

        # Calculate relative time and amplitude
        rel_time = (pick_time - trace.stats.starttime.datetime).total_seconds()
        amplitude = np.interp(rel_time, trace.times(), trace.data)

        # Build and store pick dictionary in trace
        pick_entry = {
            "time": UTCDateTime(pick_time).timestamp,
            "phase": phase,
            "amplitude": amplitude,
            "polarity": polarity
        }
        self._assign_event(trace, pick_entry, event_choice)

        if not hasattr(trace.stats, "picks"):
            trace.stats.picks = []
        trace.stats.picks.append(pick_entry)

        # Save to CSV file if configured
        csv_path = self.plot_config.get("pick_output_file")
        if csv_path:
            self.write_isp_table_manual(csv_path)
            # header_needed = not os.path.exists(csv_path)
            # with open(csv_path, "a") as f:
            #     if header_needed:
            #         f.write("id,time,phase,amplitude,polarity\n")
            #     f.write(f"{trace.id},{pick_time.isoformat()},{phase},{amplitude:.4f},{polarity}\n")

        # Add to in-memory pick tracking
        if trace.id not in self.picks:
            self.picks[trace.id] = []
        self.picks[trace.id].append((pick_time, phase, amplitude, polarity))

        # Draw pick line and update display
        self.current_pick = (trace.id, pick_time)
        self._refresh_tf_views()
        self._draw_pick_lines(trace.id, ax, pick_time)
        if self.plot_config["show_info_picks"]:
            self._update_info_box()
        self.fig.canvas.draw()

    def _draw_pick_lines(self, trace_id, ax, pick_time):
        """Draw vertical line and annotate pick info."""
        if trace_id not in self.pick_lines:
            self.pick_lines[trace_id] = []

        x = mdt.date2num(pick_time)
        color = self._pick_color(trace_id, pick_time)
        line = ax.axvline(x=x, color=color, linestyle='--', alpha=0.8)

        # Tag artists for hover/delete
        line._surfq_meta = {"trace_id": trace_id, "pick_time": pick_time, "color": color}

        # Find matching pick
        pick_info = None
        for pick in self.picks.get(trace_id, []):
            if pick[0] == pick_time:
                if isinstance(pick[0], (int, float)):
                    pick[0] = UTCDateTime(pick[0])
                if len(pick) == 4:
                    _, phase, _, polarity = pick
                    pick_info = f"{phase}, {polarity}"
                break

        # Default position for the label
        y_pos = ax.get_ylim()[1] * 0.25
        label = ax.text(
            x, y_pos, pick_info or "", fontsize=8,
            color='black', ha='left', va='bottom', rotation=0,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='black', alpha=0.6)
        )

        self.pick_lines[trace_id].append((line, label))


    def _draw_pick_all(self):
        """Redraw all pick lines."""
        for line in self.pick_lines:
            line.remove()
        self.pick_lines = []

        for tr_id, pick_list in self.picks.items():
            for pick_time, _ in pick_list:
                x = mdt.date2num(pick_time)
                for ax in self.axs:
                    line = ax.axvline(x=x, color='r', linestyle='--', alpha=0.7)
                    self.pick_lines.append(line)

    def _on_key_press(self, event):
        """Handle key presses for pick management and navigation."""
        if self._window_locked():  # command prompt running: no keys, no second prompt
            return
        key = event.key.lower() if event.key else ''

        # Generic exit flags
        if key in ("escape", "enter"):
            self._exit = True
            return

        # Add a global reference time (green dashed) at cursor across all traces
        if key == 'w' and event.inaxes in getattr(self, "axs", []):
            ref_time = mdt.num2date(event.xdata).replace(tzinfo=None)
            utc_ref_time = UTCDateTime(ref_time)
            self.last_reference = utc_ref_time
            for tr in self.trace_list:
                if not hasattr(tr.stats, "references"):
                    tr.stats.references = []
                tr.stats.references.append(utc_ref_time.timestamp)
            for ax in self.axs:
                ax.axvline(x=mdt.date2num(ref_time), color='g', linestyle='--', alpha=0.5)
            self.fig.canvas.draw()
            print(f"[INFO] Reference time added at {utc_ref_time.isoformat()}")
            return

        # Pagination: next page
        if key == 'n':
            if (self.current_page + 1) * self.plot_config["traces_per_fig"] < len(self.trace_list):
                self.current_page += 1
                self._plot_standard_traces(self.current_page)
            else:
                print("[INFO] Already at last page.")
            return

        # Pagination: previous page
        if key == 'b':
            if self.current_page > 0:
                self.current_page -= 1
                self._plot_standard_traces(self.current_page)
            else:
                print("[INFO] Already at first page.")
            self._redraw_picks()
            if self.plot_config["show_info_picks"]:
                self._update_info_box()
            self.current_pick = None
            return

        # Clear all picks
        if key == 'c':
            self._clear_picks()
            return

        # Remove the last reference time (from all traces)
        if key == 'p':
            removed_any = False
            for tr in self.trace_list:
                if hasattr(tr.stats, "references") and tr.stats.references:
                    tr.stats.references.pop()
                    removed_any = True
                    if not tr.stats.references:
                        del tr.stats.references
            if removed_any:
                print("[INFO] Last reference time removed from all traces.")
            else:
                print("[INFO] No reference times to remove.")
            self._redraw_all_reference_lines()
            self.fig.canvas.draw()
            return

        # Alias to remove last reference (kept for backward compatibility)
        if key == 'm':
            self._remove_last_reference()
            return

        # Toggle command prompt mode
        # if key == 'v':
        #     self.enable_command_prompt = True
        #     self.plot(page=self.current_page)
        #     return

        if key == 'v':
            self.enable_command_prompt = False  # ← empieza en False
            plt.show(block=False)
            self.fig.canvas.draw_idle()
            plt.pause(0.1)
            print("\n" + "=" * 55)
            print(" Command Line Interface Activated")
            print("=" * 55)
            print("[INFO] Type 'help' to see command line options or 'p' return to picking mode")
            result = self._run_prompt()
            if result == "p":
                self._register_span_selector()
                plt.show(block=True)
            elif result == "replot":
                # if we want bak to picking style set to False
                print("Backing to picking mode, press 'v' to reopen a prompt")
                self.enable_command_prompt = False
                self.plot(page=self.current_page)
            elif result == "exit":
                plt.close(self.fig)
            return

        # --- Set start time with key 'u' ---
        if key == 'u':
            if event.inaxes not in getattr(self, "axs", []) or event.xdata is None:
                print("[WARNING] Move the mouse over a trace before pressing 'i'.")
                return

            start_time = UTCDateTime(mdt.num2date(event.xdata))
            self.utc_start = start_time

            print(f"[INFO] Start time set to: {start_time.isoformat()}")

            self._draw_time_window()
            return

        # --- Set end time with key 'i' ---
        if key == 'i':
            if event.inaxes not in getattr(self, "axs", []) or event.xdata is None:
                print("[WARNING] Move the mouse over a trace before pressing 'o'.")
                return

            end_time = UTCDateTime(mdt.num2date(event.xdata))
            self.utc_end = end_time

            print(f"[INFO] End time set to: {end_time.isoformat()}")

            self._draw_time_window()
            return

        # Interactive pick with prompt at cursor time
        if key == 'e' and self.plot_config["backend"] != "Qt5Agg":
            if event.inaxes not in getattr(self, "axs", []) or event.xdata is None:
                print("[WARNING] Move the mouse over a trace before pressing 'e'.")
                return

            ax = event.inaxes
            try:
                tr_idx = next(i for i, a in enumerate(self.axs) if a == ax)
            except StopIteration:
                print("[WARNING] Clicked axis not found.")
                return

            # Use the trace actually shown in this subplot page/sort order
            try:
                trace = self.displayed_traces[tr_idx]
            except Exception:
                print("[WARNING] No displayed trace found for this subplot.")
                return

            pick_time = mdt.num2date(event.xdata).replace(tzinfo=None)

            # Ask for pick type, polarity and event
            phase, polarity, event_choice = self._ask_pick(trace, pick_time)

            # Calculate relative time and amplitude at the cursor
            rel_time = (pick_time - trace.stats.starttime.datetime).total_seconds()
            amplitude = np.interp(rel_time, trace.times(), trace.data)

            # Persist into trace header
            pick_entry = {
                "time": UTCDateTime(pick_time).timestamp,
                "phase": phase,
                "amplitude": amplitude,
                "polarity": polarity
            }
            self._assign_event(trace, pick_entry, event_choice)
            if not hasattr(trace.stats, "picks"):
                trace.stats.picks = []
            trace.stats.picks.append(pick_entry)

            # Mirror into in-memory structure
            if trace.id not in self.picks:
                self.picks[trace.id] = []
            self.picks[trace.id].append((pick_time, phase, amplitude, polarity))

            # Save to ISP/CSV (overwrite with current picks)
            csv_path = self.plot_config.get("pick_output_file")
            if csv_path:
                self.write_isp_table_manual(csv_path)

            # Draw pick line + update side box
            self.current_pick = (trace.id, pick_time)
            self._refresh_tf_views()
            self._draw_pick_lines(trace.id, ax, pick_time)
            if self.plot_config["show_info_picks"]:
                self._update_info_box()
            self.fig.canvas.draw()
            print(f"[INFO] Pick added: {trace.id} at {pick_time.strftime('%H:%M:%S')}, phase ({phase},{polarity}), "
                  f" amplitude {amplitude}")
            return

        # Delete a pick under the cursor (hover highlight)
        if key in ('d', 'delete', 'backspace'):
            if self._hover:
                trace_id, line, label, pick_time = self._hover
                if trace_id is not None and pick_time is not None:
                    self._delete_pick(trace_id, pick_time)
                    print(f"[INFO] Deleted pick on {trace_id} at {pick_time.strftime('%H:%M:%S.%f')[:-3]}")
                else:
                    print("[INFO] No pick under cursor to delete.")
            else:
                print("[INFO] Hover a pick (red dashed line) and press D/Delete/Backspace to remove it.")
            return

        # Quick-pick hotkeys at cursor (1–6)
        if key in ['1', '2', '3', '4', '5', '6']:
            if event.inaxes not in getattr(self, "axs", []) or event.xdata is None:
                print("[WARNING] Move your mouse over a trace before pressing 1–6 to pick.")
                return

            key_map = {
                '1': ("P", "?"),
                '2': ("P", "U"),
                '3': ("P", "D"),
                '4': ("S", "?"),
                '5': ("S", "U"),
                '6': ("S", "D"),
            }
            phase, polarity = key_map[key]

            ax = event.inaxes
            try:
                tr_idx = next(i for i, a in enumerate(self.axs) if a == ax)
            except StopIteration:
                print("[WARNING] Could not find axis index.")
                return

            try:
                trace = self.displayed_traces[tr_idx]
            except Exception:
                print("[WARNING] No displayed trace found for this subplot.")
                return

            pick_time = mdt.num2date(event.xdata).replace(tzinfo=None)
            rel_time = (pick_time - trace.stats.starttime.datetime).total_seconds()
            amplitude = np.interp(rel_time, trace.times(), trace.data)

            pick_entry = {
                "time": UTCDateTime(pick_time).timestamp,
                "phase": phase,
                "amplitude": amplitude,
                "polarity": polarity
            }
            self._assign_event(trace, pick_entry)  # event chosen by time

            if not hasattr(trace.stats, "picks"):
                trace.stats.picks = []
            trace.stats.picks.append(pick_entry)

            if trace.id not in self.picks:
                self.picks[trace.id] = []
            self.picks[trace.id].append((pick_time, phase, amplitude, polarity))

            csv_path = self.plot_config.get("pick_output_file")
            if csv_path:
                self.write_isp_table_manual(csv_path)

            self.current_pick = (trace.id, pick_time)
            self._refresh_tf_views()
            self._draw_pick_lines(trace.id, ax, pick_time)
            if self.plot_config["show_info_picks"]:
                self._update_info_box()
            self.fig.canvas.draw()
            print(f"[INFO] Pick added: {trace.id} at {pick_time.strftime('%H:%M:%S')}, phase ({phase},{polarity}), "
                  f" amplitude {amplitude}")
            return

    def _draw_time_window(self):
        """Draw start/end time window on all axes."""

        if self.axs is None:
            return

        # Remove previous blue lines + labels
        for ax in self.axs:
            lines_to_remove = [
                line for line in ax.lines
                if line.get_linestyle() == '--' and line.get_color() == 'blue'
            ]
            for line in lines_to_remove:
                line.remove()

            texts_to_remove = [
                txt for txt in ax.texts
                if txt.get_text() in ('Start', 'End')
            ]
            for txt in texts_to_remove:
                txt.remove()

        # Draw new ones if defined
        for ax in self.axs:
            if self.utc_start:
                xmin = mdt.date2num(self.utc_start.datetime)
                ax.axvline(x=xmin, color='blue', linestyle='--', alpha=0.5)

            if self.utc_end:
                xmax = mdt.date2num(self.utc_end.datetime)
                ax.axvline(x=xmax, color='blue', linestyle='--', alpha=0.5)

        # Labels only on first axis
        if self.axs is not None and len(self.axs) > 0:
            ax0 = self.axs[0]
            ylim = ax0.get_ylim()

            if self.utc_start:
                xmin = mdt.date2num(self.utc_start.datetime)
                ax0.text(xmin, ylim[1] * 0.95, 'Start',
                         color='blue', fontsize=8,
                         ha='left', va='top',
                         bbox=dict(fc='white', alpha=0.6))

            if self.utc_end:
                xmax = mdt.date2num(self.utc_end.datetime)
                ax0.text(xmax, ylim[1] * 0.95, 'End',
                         color='blue', fontsize=8,
                         ha='right', va='top',
                         bbox=dict(fc='white', alpha=0.6))

    def _redraw_picks(self):
        """Redraw all pick lines only on their corresponding axes."""

        # Clear previous lines
        for lines in self.pick_lines.values():
            for line, label in lines:
                line.remove()
                label.remove()
        self.pick_lines = {}

        # Sanity check
        if not hasattr(self, "displayed_traces") or self.axs is None:
            return

        # Build map from trace ID → axis
        trace_id_to_ax = {
            tr.id: ax for tr, ax in zip(self.displayed_traces, self.axs)
        }
        spans = {tr.id: (tr.stats.starttime, tr.stats.endtime) for tr in self.displayed_traces}

        # Redraw picks for visible traces
        for trace_id, pick_list in self.picks.items():
            ax = trace_id_to_ax.get(trace_id)
            if ax is None:
                continue  # Not shown in current figure
            t1, t2 = spans[trace_id]
            for pick in pick_list:
                pt = pick[0]
                # picks keep their absolute time: after synch / shift they may fall far
                # outside the trace, and drawing them there breaks the figure
                if not (t1 <= UTCDateTime(pt) <= t2):
                    continue
                self._draw_pick_lines(trace_id, ax, pt)

        self._draw_events()
        self.fig.canvas.draw()

    def _clear_picks(self, event=None):
        # Clear internal pick records
        self.picks.clear()

        # Clear from trace.stats if exists
        for trace in self.trace_list:
            if hasattr(trace.stats, "picks"):
                del trace.stats.picks

        # Remove pick lines from plot
        for lines in self.pick_lines.values():
            for line, label in lines:
                line.remove()
                label.remove()
        self.pick_lines = {}

        # Imported events go with the picks
        self.events = []
        self._pick_event = {}
        self._pick_archive = []
        self._pick_order = {}
        self._hidden_events = []
        self._hidden_free = []
        self._remove_event_artists()

        self.current_pick = None
        if self.plot_config["show_info_picks"]:
            self._update_info_box()
        self.fig.canvas.draw()

    def get_picks(self):
        """Return picks as {trace_id: [UTCDateTime]}."""
        return {k: [UTCDateTime(p) for p in v]
                for k, v in self.picks.items() if v}

    def _update_info_box(self):

        """Update the side info box with picks."""

        lines = []
        for tr_id, pick_list in self.picks.items():
            for pick in pick_list:
                if len(pick) == 4:
                    pt, ptype, amp, pol = pick
                else:
                    pt, ptype, amp = pick
                    pol = "?"
                time_str = pt.strftime('%H:%M:%S.%f')[:-3]
                lines.append(f"{tr_id}: {time_str} ({ptype}, {pol}) amp={amp:.2f}")

        self.info_box.set_text('\n'.join(lines))

    def set_pick_type(self, pick_type: str):
        """Set current pick type (e.g., 'P', 'S', etc.)"""
        self.pick_type = pick_type.upper()
        print(f"[INFO] Pick type set to: {self.pick_type}")

    def _redraw_all_reference_lines(self):
        """Remove old reference lines and redraw all from trace stats."""
        # Remove previous green reference lines
        for ax in self.axs:
            lines_to_remove = [line for line in ax.lines if line.get_color() == 'g' and line.get_linestyle() == '--']
            for line in lines_to_remove:
                line.remove()

        # Redraw reference lines from stats
        for tr in self.trace_list:
            if hasattr(tr.stats, "references"):
                for ref_time in tr.stats.references:
                    if isinstance(ref_time, (float, int)):
                        x = mdt.date2num(UTCDateTime(ref_time).datetime)
                    else:
                        x = mdt.date2num(ref_time.datetime)
                    for ax in self.axs:
                        ax.axvline(x=x, color='g', linestyle='--', alpha=0.5)

        self.fig.canvas.draw()

    def _remove_last_reference(self):
        """Remove the last reference time from all traces and update the plot."""
        removed_any = False

        for tr in self.trace_list:
            if hasattr(tr.stats, "references") and tr.stats.references:
                tr.stats.references.pop()
                removed_any = True

        if removed_any:
            print("[INFO] Last reference time removed from all traces.")
            self._redraw_all_reference_lines()
        else:
            print("[INFO] No reference times found to remove.")

    def _window_copy(self, trace):
        """Copy of the trace trimmed to the plot window (utc_start / utc_end). Never modifies the original."""
        tr = trace.copy()
        if self.utc_start is not None or self.utc_end is not None:
            tr.trim(starttime=self.utc_start, endtime=self.utc_end)
        return tr

    def _plot_single_spectrum(self, idx, axis_type, mode="fft", order=20, nsig=None, scaling="fourier"):

        self._exit = False
        trace = self._window_copy(self.displayed_traces[idx])
        spectrum, freqs = SpectrumTool.compute_spectrum(trace.data, trace.stats.delta, mode=mode,
                                                        order=order, nsig=nsig, scaling=scaling)

        fig, ax = plt.subplots()

        if axis_type == "loglog":
            ax.loglog(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
        elif axis_type == "xlog":
            ax.semilogx(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
        elif axis_type == "ylog":
            ax.semilogy(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
        elif axis_type == "linlin":
            ax.plot(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)

        if axis_type != "linlin":
            ax.set_ylim(spectrum[1:].min() / 10.0, spectrum[1:].max() * 100.0)

        ax.set_xlim(freqs[1], freqs[-1])

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(SpectrumTool.spectrum_ylabel(scaling, mode))
        ax.set_title(f"Spectrum for {trace.id}  [{self._spectrum_label(mode, order, nsig)}]")
        ax.legend()
        plt.grid(True, which="both", ls="-", color='grey', alpha=0.4)
        plt.tight_layout()
        cid = fig.canvas.mpl_connect("key_press_event", self._on_key_press)

        def on_close(event):
            pass  # nothing needed, just let it close

        fig.canvas.mpl_connect("close_event", on_close)
        fig.canvas.mpl_disconnect(cid)
        plt.show(block=False)  # non-blocking, return immediately to run()

    def _plot_all_spectra(self, axis_type, mode="fft", order=20, nsig=None, scaling="fourier"):

        self._exit = False
        self.fig_spec, self.ax_spec = plt.subplots()

        traces = [self._window_copy(tr) for tr in self.displayed_traces]

        ymin, ymax = np.inf, -np.inf
        for trace in traces:
            try:
                spectrum, freqs = SpectrumTool.compute_spectrum(trace.data, trace.stats.delta, mode=mode,
                                                                order=order, nsig=nsig, scaling=scaling)
            except Exception as e:
                print(f"[WARN] {trace.id}: spectrum failed ({e}), skipped.")
                continue

            if axis_type == "loglog":
                self.ax_spec.loglog(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
            elif axis_type == "xlog":
                self.ax_spec.semilogx(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
            elif axis_type == "ylog":
                self.ax_spec.semilogy(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)
            elif axis_type == "linlin":
                self.ax_spec.plot(freqs[1:], spectrum[1:], label=trace.id, linewidth=0.75)

            ymin = min(ymin, spectrum[1:].min())
            ymax = max(ymax, spectrum[1:].max())

        if axis_type != "linlin" and np.isfinite(ymin) and ymin > 0:
            self.ax_spec.set_ylim(ymin / 10.0, ymax * 100.0)

        self.ax_spec.set_xlabel("Frequency (Hz)")
        self.ax_spec.set_ylabel(SpectrumTool.spectrum_ylabel(scaling, mode))
        self.ax_spec.set_title(f"Spectra [{self._spectrum_label(mode, order, nsig)}]")
        self.ax_spec.legend(fontsize=6)
        plt.grid(True, which="both", ls="-", color='grey')
        plt.tight_layout()
        cid = self.fig_spec.canvas.mpl_connect("key_press_event", self._on_key_press)

        def on_close(event):
            pass  # nothing needed, just let it close

        self.fig_spec.canvas.mpl_connect("close_event", on_close)
        self.fig_spec.canvas.mpl_disconnect(cid)
        plt.show(block=False)  # non-blocking, return immediately to run()

    @staticmethod
    def _spectrum_label(mode, order, nsig):
        """Text for the title: method plus the parameters that apply to it."""
        if mode in PSEUDO_MODES:
            return f"{mode}, order {order}, nsig {nsig}"
        if mode in ("burg", "yule", "covar", "modcovar", "minvar"):
            return f"{mode}, order {order}"
        return mode

    # ==================================================================
    #  PICKS IN THE SPECTROGRAM / CWT WINDOWS (show, add, delete)
    # ==================================================================
    def _attach_tf_picks(self, fig, ax_wave, ax_tf, original, copy, dates):
        """
        Show the picks (and events) of 'original' on a spectrogram / CWT window
        and let the user edit them there, as in the seismogram window:
          keys 1-6     quick picks at the cursor (P?, PU, PD, S?, SU, SD)
          e / dbl-click pick asking phase, polarity, event (after 'p', see below)
          d            delete the pick under the cursor
        The picks belong to the original trace: the pick file, the seismogram
        window and every other spectrogram / CWT window are updated.
        x axis: seconds from copy.stats.starttime, or matplotlib dates (dates=True).
        """
        view = {"fig": fig, "ax_wave": ax_wave, "ax_tf": ax_tf, "trace_id": original.id,
                "original": original, "copy": copy, "dates": dates,
                "t0": copy.stats.starttime, "artists": [], "lines": []}
        self._tf_views.append(view)
        canvas = fig.canvas
        view["cids"] = [
            canvas.mpl_connect("key_press_event", lambda e: self._tf_on_key(view, e)),
            canvas.mpl_connect("button_press_event", lambda e: self._tf_on_click(view, e)),
            canvas.mpl_connect("close_event", lambda e: self._tf_close(view)),
        ]
        self._tf_draw(view)

    def _tf_close(self, view):
        if view in self._tf_views:
            self._tf_views.remove(view)

    def _tf_x(self, view, t):
        """x coordinate of a UTCDateTime in a TF window."""
        return mdt.date2num(t.datetime) if view["dates"] else (t - view["t0"])

    def _tf_time(self, view, x):
        """UTCDateTime of an x coordinate in a TF window."""
        if view["dates"]:
            return UTCDateTime(mdt.num2date(x).replace(tzinfo=None))
        return view["t0"] + float(x)

    def _tf_trace(self, view):
        """The trace that owns the picks now (the list may have been replaced: cut, b2f...)."""
        tr = view["original"]
        if any(t is tr for t in self.trace_list):
            return tr
        same = [t for t in self.trace_list if t.id == view["trace_id"]]
        if same:
            view["original"] = same[0]
            return same[0]
        return None

    def _refresh_tf_views(self):
        for view in list(self._tf_views):
            try:
                if not plt.fignum_exists(view["fig"].number):
                    self._tf_views.remove(view)
                    continue
                self._tf_draw(view)
            except Exception as e:
                print(f"[WARN] Could not update the picks of a spectrogram/CWT window: {e}")

    def _tf_draw(self, view):
        """(Re)draw picks and events on both panels of a TF window."""
        import matplotlib.patheffects as pe

        for artist in view["artists"]:
            try:
                artist.remove()
            except Exception:
                pass
        view["artists"], view["lines"] = [], []
        tr = self._tf_trace(view)
        ax_w, ax_tf = view["ax_wave"], view["ax_tf"]
        t1, t2 = view["copy"].stats.starttime, view["copy"].stats.endtime
        halo = [pe.withStroke(linewidth=2.6, foreground="black")]

        for p in (getattr(tr.stats, "picks", []) or []) if tr is not None else []:
            if p.get("time") is None:
                continue
            t = UTCDateTime(p["time"])
            if not (t1 <= t <= t2):
                continue
            x = self._tf_x(view, t)
            color = self._pick_color(tr.id, t.datetime)
            line = ax_w.axvline(x, color=color, linestyle="--", alpha=0.8)
            line._surfq_tf = t.datetime  # pick time, for delete
            tf_line = ax_tf.axvline(x, color="white", linestyle="--", linewidth=1.0,
                                    alpha=0.9, path_effects=halo)
            tf_line._surfq_tf = t.datetime
            label = ax_w.text(x, 0.97, f"{p.get('phase', '?')}, {p.get('polarity', '?')}",
                              transform=ax_w.get_xaxis_transform(), fontsize=8, color="black",
                              ha="left", va="top", clip_on=True,
                              bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.7))
            view["artists"] += [line, tf_line, label]
            view["lines"] += [line, tf_line]

        if self.plot_config.get("show_events", True):
            for ev in self.events:
                t = ev.get("time")
                if t is None or not (t1 <= t <= t2):
                    continue
                color = ev.get("color", "tab:purple")
                x = self._tf_x(view, t)
                view["artists"].append(ax_w.axvline(x, color=color, linestyle="-", linewidth=1.2, alpha=0.8))
                view["artists"].append(ax_tf.axvline(x, color=color, linestyle="-", linewidth=1.2,
                                                     alpha=0.9, path_effects=halo))
                view["artists"].append(ax_w.text(x, 0.03, ev["label"], transform=ax_w.get_xaxis_transform(),
                                                 fontsize=7, color="white", ha="center", va="bottom",
                                                 clip_on=True,
                                                 bbox=dict(boxstyle="round,pad=0.2", fc=color, ec=color,
                                                           alpha=0.85)))
        view["fig"].canvas.draw_idle()

    def _tf_cursor(self, view, event, what):
        """Trace and time under the cursor in a TF window, or (None, None) with a hint."""
        if event.inaxes not in (view["ax_wave"], view["ax_tf"]) or event.xdata is None:
            print(f"[WARNING] Move the mouse over the waveform or the {what} panel first.")
            return None, None
        tr = self._tf_trace(view)
        if tr is None:
            print(f"[WARNING] {view['trace_id']} is no longer loaded (cut / rotate?): picks cannot be edited here.")
            return None, None
        return tr, self._tf_time(view, event.xdata)

    def _tf_add_pick(self, view, tr, t, phase, polarity, event_choice=None):
        """Add a pick to the original trace (same as in the seismogram window)."""
        pick_time = t.datetime
        rel = t - tr.stats.starttime
        amplitude = float(np.interp(rel, tr.times(), tr.data)) if tr.stats.npts else float("nan")
        entry = {"time": t.timestamp, "phase": phase, "amplitude": amplitude, "polarity": polarity}
        self._assign_event(tr, entry, event_choice)
        if not hasattr(tr.stats, "picks"):
            tr.stats.picks = []
        tr.stats.picks.append(entry)
        self.picks.setdefault(tr.id, []).append((pick_time, phase, amplitude, polarity))
        csv_path = self.plot_config.get("pick_output_file")
        if csv_path:
            self.write_isp_table_manual(csv_path)
        self.current_pick = (tr.id, pick_time)

        # seismogram window (also when it is locked by the command prompt)
        if self.fig is not None and plt.fignum_exists(self.fig.number) and self.axs is not None:
            for ax, shown in zip(self.axs, getattr(self, "displayed_traces", []) or []):
                if shown.id == tr.id:
                    self._draw_pick_lines(tr.id, ax, pick_time)
                    if self.plot_config["show_info_picks"]:
                        self._update_info_box()
                    self.fig.canvas.draw_idle()
                    break
        self._refresh_tf_views()
        print(f"[INFO] Pick added: {tr.id} at {t.strftime('%H:%M:%S.%f')[:-3]}, phase ({phase},{polarity})")

    def _tf_on_key(self, view, event):
        try:
            self._tf_on_key_inner(view, event)
        finally:
            self._reprompt()

    def _tf_on_key_inner(self, view, event):
        key = event.key.lower() if event.key else ""
        quick = {"1": ("P", "?"), "2": ("P", "U"), "3": ("P", "D"),
                 "4": ("S", "?"), "5": ("S", "U"), "6": ("S", "D")}
        if key in quick:
            tr, t = self._tf_cursor(view, event, "time-frequency")
            if tr is not None:
                self._tf_add_pick(view, tr, t, *quick[key])
            return
        if key == "e":
            self._tf_dialog_pick(view, event)
            return
        if key in ("d", "delete", "backspace"):
            self._tf_delete_at(view, event)

    def _tf_on_click(self, view, event):
        if getattr(event, "dblclick", False) and event.button == MouseButton.LEFT:
            try:
                self._tf_dialog_pick(view, event)
            finally:
                self._reprompt()

    def _tf_dialog_pick(self, view, event):
        """Pick asking phase / polarity / event in the terminal (like 'e' / double-click)."""
        if self._prompt_open:
            # the terminal is already waiting for a command ('>>'): a second input()
            # inside it would mix both. Quick keys need no typing.
            print("\n[INFO] While the command prompt is active, pick here with keys 1-6 "
                  "(1 P?, 2 PU, 3 PD, 4 S?, 5 SU, 6 SD) and delete with d. "
                  "'e' and double-click work after 'p'.")
            return
        tr, t = self._tf_cursor(view, event, "time-frequency")
        if tr is None:
            return
        phase, polarity, event_choice = self._ask_pick(tr, t.datetime)
        self._tf_add_pick(view, tr, t, phase, polarity, event_choice)

    def _tf_delete_at(self, view, event):
        """Delete the pick nearest to the cursor (within the hover tolerance, in pixels)."""
        ax = event.inaxes
        if ax not in (view["ax_wave"], view["ax_tf"]) or event.x is None:
            print("[INFO] Move the mouse onto a pick (dashed line) and press d to delete it.")
            return
        best, best_px = None, self._hover_tol_px + 1
        for line in view["lines"]:
            if line.axes is not ax:
                continue
            x_px = ax.transData.transform((line.get_xdata()[0], 0))[0]
            if abs(x_px - event.x) < best_px:
                best, best_px = line, abs(x_px - event.x)
        if best is None:
            print("[INFO] No pick under the cursor (move closer to the dashed line).")
            return
        tr = self._tf_trace(view)
        if tr is None:
            print(f"[WARNING] {view['trace_id']} is no longer loaded: the pick cannot be deleted here.")
            return
        pick_time = best._surfq_tf
        # the time stored in self.picks for this pick (tolerant match)
        for q in self.picks.get(tr.id, []):
            if abs((q[0] - pick_time).total_seconds()) < 1e-3:
                pick_time = q[0]
                break
        self._delete_pick(tr.id, pick_time)  # also redraws every TF window
        print(f"[INFO] Deleted pick on {tr.id} at {pick_time.strftime('%H:%M:%S.%f')[:-3]}")

    def _plot_spectrogram(self, idx, win_sec=5.0, overlap_percent=50.0, clip=None,
                          method="multitaper", nw=None, dates=False):

        self._exit = False
        trace = self._window_copy(self.displayed_traces[idx])

        try:
            stime = self.utc_start
        except:
            stime = trace.stats.starttime

        try:
            etime = self.utc_end
        except:
            etime = trace.stats.endtime

        print("Spectrogram window: ", stime, etime)

        print(idx, int(win_sec * trace.stats.sampling_rate), (100 - overlap_percent) * 1E-2,
            method, nw)


        spectrum, num_steps, t, f = SpectrumTool.compute_spectrogram(trace.data, win=int(win_sec * trace.stats.sampling_rate),
            dt=trace.stats.delta, linf=0, lsup=int(trace.stats.sampling_rate // 2),
            step_percentage=(100 - overlap_percent) * 1E-2, method=method, nw=nw)

        # --- Set up GridSpec with reserved space for colorbar ---
        self.fig_spec = plt.figure(figsize=(10, 5))

        gs = gridspec.GridSpec(2, 2, width_ratios=[1, 0.03], height_ratios=[1, 1],
            hspace=0.02, wspace=0.02)

        ax_waveform = self.fig_spec.add_subplot(gs[0, 0])
        ax_spec = self.fig_spec.add_subplot(gs[1, 0], sharex=ax_waveform)
        ax_cbar = self.fig_spec.add_subplot(gs[1, 1])

        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))
        ax_waveform.yaxis.set_major_formatter(formatter)

        # ------------------------------------------------------
        # X coordinates
        # ------------------------------------------------------
        if dates:

            import matplotlib.dates as mdates

            start_num = mdates.date2num(trace.stats.starttime.datetime)
            waveform_x = (start_num + trace.times() / 86400.0)
            spec_x = (start_num + np.asarray(t) / 86400.0)
            locator = mdates.AutoDateLocator()
            ax_spec.xaxis.set_major_locator(locator)
            ax_spec.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

            ax_spec.set_xlabel("Date / Time [UTC]")

        else:

            waveform_x = trace.times()
            spec_x = t
            ax_spec.set_xlabel("Time [s]")

        ax_waveform.set_xlim(spec_x[0], spec_x[-1])
        # --- Plot waveform ---
        ax_waveform.plot(waveform_x, trace.data, linewidth=0.75)
        ax_waveform.set_title(f"Spectrogram for {trace.id}")
        ax_waveform.tick_params(labelbottom=False)

        # ------------------------------------------------------
        # Convert spectrum to relative dB
        # ------------------------------------------------------
        spectrum = 10 * np.log10(spectrum / np.max(spectrum))

        # Compute water level
        if clip is not None:
            spectrum = np.clip(spectrum,a_min=clip, a_max=0)

        # --- Plot spectrogram ---
        pcm = ax_spec.pcolormesh(spec_x, f, spectrum,
            shading="auto", cmap="rainbow", vmin=np.min(spectrum), vmax=0)

        ax_waveform.set_ylabel("Amplitude")
        ax_spec.set_ylabel("Frequency [Hz]")

        # --- Add colorbar without shifting axes ---
        cbar = self.fig_spec.colorbar(pcm, cax=ax_cbar, orientation="vertical")
        cbar.set_label("Power [dB]")

        # picks / events of the trace, editable here (keys 1-6, e, double-click, d)
        self._attach_tf_picks(self.fig_spec, ax_waveform, ax_spec,
                              self.displayed_traces[idx], trace, dates)

        plt.show(block=False)

    def _plot_wavelet(self, idx, wavelet_type, param, **kwargs):
        self._exit = False

        if wavelet_type == "cm":
            wavelet_type = "Complex Morlet"
        elif wavelet_type == "mh":
            wavelet_type = "Mexican Hat"
        elif wavelet_type == "pa":
            wavelet_type = "Paul"

        param = float(param)
        tr = self._window_copy(self.displayed_traces[idx])

        f_min = kwargs.pop("fmin", 0.5)
        f_max = kwargs.pop("fmax", tr.stats.sampling_rate // 2)
        clip = kwargs.pop("clip", None)
        dates = kwargs.pop("dates", False)

        try:
            stime = self.utc_start
        except:
            stime = tr.stats.starttime

        try:
            etime = self.utc_end
        except:
            etime = tr.stats.endtime

        print("CWT window: ", stime, etime)

        tr.trim(starttime=stime, endtime=etime)

        cw = ConvolveWaveletScipy(tr, m=int(param))

        tt = int(tr.stats.sampling_rate / f_min)

        cw.setup_wavelet(wmin=param, wmax=param, tt=tt, fmin=f_min, fmax=f_max,
            voices_per_octave=16, use_wavelet=wavelet_type, m=param,
                         decimate=False)

        scalogram2 = cw.scalogram_in_dbs()

        # Compute water level
        if clip is not None:
            scalogram2 = np.clip(scalogram2, a_min=clip, a_max=0)

        t = np.linspace(0, tr.stats.delta * scalogram2.shape[1], scalogram2.shape[1])

        f = np.logspace(np.log10(f_min), np.log10(f_max), scalogram2.shape[0])

        c_f = param / (2 * math.pi)

        ff = f      # same log-spaced axis as the scalogram

        pred = ((math.sqrt(2) * c_f / ff) - (math.sqrt(2) * c_f / f_max))

        pred_comp = t[len(t) - 1] - pred

        # ------------------------------------------------------
        # X coordinates
        #
        # Matplotlib dates are expressed in days, therefore
        # seconds are converted using / 86400.
        # ------------------------------------------------------
        if dates:

            import matplotlib.dates as mdates

            start_num = mdates.date2num(tr.stats.starttime.datetime)
            waveform_x = (start_num + tr.times() / 86400.0)
            spec_x = (start_num + t / 86400.0)

            # pred and pred_comp are also time coordinates
            pred_x = (start_num + pred / 86400.0)
            pred_comp_x = (start_num + pred_comp / 86400.0)

        else:

            waveform_x = tr.times()
            spec_x = t

            pred_x = pred
            pred_comp_x = pred_comp

        # Mesh for the scalogram
        x, y = np.meshgrid(spec_x, f)

        # --- Set up GridSpec with reserved space for colorbar ---
        self.fig_spec = plt.figure(figsize=(10, 5))

        gs = gridspec.GridSpec(2,2, width_ratios=[1, 0.03], height_ratios=[1, 1], hspace=0.02,
            wspace=0.02)

        ax_waveform = self.fig_spec.add_subplot(gs[0, 0])
        ax_spec = self.fig_spec.add_subplot(gs[1, 0], sharex=ax_waveform)
        ax_cbar = self.fig_spec.add_subplot(gs[1, 1])
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((0, 0))
        ax_waveform.yaxis.set_major_formatter(formatter)

        # --- Plot waveform ---
        ax_waveform.plot(waveform_x, tr.data, linewidth=0.75)

        ax_waveform.set_title(f"CWT Scalogram for {tr.id}")

        ax_waveform.tick_params(labelbottom=False)

        # --- Plot scalogram ---
        pcm = ax_spec.pcolormesh(x, y, scalogram2, shading="auto", cmap="rainbow",
                                 vmin=np.min(scalogram2), vmax=0)

        ax_spec.fill_between(pred_x, ff, f_min, color="black", edgecolor="red", alpha=0.3)
        ax_spec.fill_between(pred_comp_x, ff, f_min, color="black", edgecolor="red", alpha=0.3)

        ax_waveform.set_ylabel("Amplitude")
        ax_spec.set_ylim([np.min(f), np.max(f)])
        ax_spec.set_yscale("log")
        ax_spec.set_ylabel("Frequency [Hz]")

        # ------------------------------------------------------
        # X axis
        # ------------------------------------------------------
        if dates:

            locator = mdates.AutoDateLocator()
            ax_spec.xaxis.set_major_locator(locator)
            ax_spec.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax_spec.set_xlabel("Date / Time [UTC]")

        else:

            ax_spec.set_xlabel("Time [s]")

        # --- Add colorbar without shifting axes ---
        cbar = self.fig_spec.colorbar(pcm, cax=ax_cbar, orientation="vertical")

        cbar.set_label("Power [dB]")

        # picks / events of the trace, editable here (keys 1-6, e, double-click, d)
        self._attach_tf_picks(self.fig_spec, ax_waveform, ax_spec,
                              self.displayed_traces[idx], tr, dates)

        plt.show(block=False)


    def _plot_stack(self, tr:Trace):
        self._exit = False
        def _hms_tenths(x, pos=None):
            d = mdt.num2date(x) + timedelta(milliseconds=50)  # round to nearest 0.1 s
            return f"{d:%H:%M:%S}.{d.microsecond // 100000}"

        self.fig_stack, ax = plt.subplots(figsize=(8, 5))
        starttime = tr.stats.starttime
        t = tr.times("matplotlib")
        ax.plot(t, tr.data, linewidth=1.0, label=f"{tr.id}")
        # annotation
        date_str = starttime.strftime("%Y-%m-%d")
        textstr = f"JD {starttime.julday} / {starttime.year}\n{date_str}"
        ax.text(0.01, 0.95, textstr, transform=ax.transAxes, fontsize=8,
                va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', ec='gray', alpha=0.5))

        # x-axis formatting
        ax.xaxis_date()
        ax.xaxis.set_major_locator(mdt.AutoDateLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(_hms_tenths))
        self.fig_stack.tight_layout()

        cid = self.fig_stack.canvas.mpl_connect("key_press_event", self._on_key_press)
        # Poll until the figure is closed
        def on_close(event):
            pass  # nothing needed, just let it close
        self.fig_stack.canvas.mpl_connect("close_event", on_close)
        self.fig_stack.canvas.mpl_disconnect(cid)
        plt.show(block=False)  # non-blocking, return immediately to run()

    def _slowness_map(self, **kwargs):

        self._exit = False
        try:
            plt.close(self.fig_slow_map)
        except:
            pass

        self.fmin = kwargs.pop("fmin", 0.8)
        self.fmax = kwargs.pop("fmax", 2.2)
        self.smax = kwargs.pop("smax", 0.3)
        self.slow_grid = kwargs.pop("slow_grid", 0.05)
        self.method_beam = kwargs.pop("method", "FK")
        self.nsignals = kwargs.pop("nsignals", 1)

        traces = Stream(self.trace_list)

        try:
            stime = self.utc_start
        except:
            stime = traces.stats.starttime

        try:
            etime = self.utc_end
        except:
            etime = traces.stats.endtime

        print("Slowness Map time window: ", stime, etime)

        traces_fk = traces.copy()
        traces_fk.trim(starttime=stime, endtime=etime)

        try:
            timewindow = etime - stime

            selection = MseedUtil.filter_inventory_by_stream(traces_fk, self.inventory)
            wavenumber = array_analysis.array()

            if self.method_beam in ["FK", "CAPON", "MTP.COHERENCE"]:
                Z, Sxpow, Sypow, coord = wavenumber.FKCoherence(
                    traces, selection, stime, self.fmin, self.fmax, self.smax, timewindow,
                    self.slow_grid, self.method_beam)
            elif self.method_beam == "MUSIC":
                Z, Sxpow, Sypow, coord = wavenumber.run_music(
                    traces, selection, stime, self.fmin, self.fmax,
                    self.smax, timewindow, self.slow_grid, self.nsignals)

            backacimuth = wavenumber.azimuth2mathangle(np.arctan2(Sypow, Sxpow) * 180 / np.pi)
            slowness = np.hypot(Sxpow, Sypow)

            Sx = np.arange(-1 * self.smax, self.smax, self.slow_grid)[np.newaxis]
            nx = len(Sx[0])
            x = y = np.linspace(-1 * self.smax, self.smax, nx)
            X, Y = np.meshgrid(x, y)

            info_text = (
                f"Slowness: {slowness[0]:.2f} s/km\n"
                f"Azimuth: {backacimuth[0]:.2f}°\n"
                f"Power: {np.max(Z):.2f}")
            print(info_text)

            if self.method_beam == "FK":
                clabel = "FK Normalized Power"
            elif self.method_beam == "CAPON":
                clabel = "CAPON Power"
            elif self.method_beam == "MTP.COHERENCE":
                clabel = "Multitaper Magnitude Coherence"
            elif self.method_beam == "MUSIC":
                clabel = "MUSIC Pseudospectrum"

            self.fig_slow_map, ax_slow = plt.subplots(figsize=(8, 5))
            contour = ax_slow.contourf(X, Y, Z, cmap="rainbow", levels=50)
            ax_slow.set_xlabel("Sx (s/km)")
            ax_slow.set_ylabel("Sy (s/km)")
            ax_slow.text(
                0.02, 0.98, info_text,
                transform=ax_slow.transAxes,
                ha="left", va="top",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8)
            )

            cbar = plt.colorbar(contour, ax=ax_slow)
            cbar.set_label(clabel)
            plt.tight_layout()
            cid = self.fig_slow_map.canvas.mpl_connect("key_press_event", self._on_key_press)
            plt.show(block=False)

            while plt.fignum_exists(self.fig_slow_map.number) and not self._exit:
                plt.pause(0.2)
                time.sleep(0.1)
            self.fig_slow_map.canvas.mpl_disconnect(cid)
        except Exception as e:
            print(f"[ERROR] Could not compute or plot FK coherence: {e}")

    def _run_fk(self, **kwargs):

        self._exit = False
        try:
            plt.close(self.fig_fk)
            plt.close(self.fig_slow_map)
        except:
            pass

        self.timewindow = kwargs.pop("timewindow", 3)
        self.overlap = kwargs.pop("overlap", 0.05)
        self.fmin = kwargs.pop("fmin", 0.8)
        self.fmax = kwargs.pop("fmax", 2.2)
        self.smax = kwargs.pop("smax", 0.3)
        self.slow_grid = kwargs.pop("slow_grid", 0.05)
        self.method_beam = kwargs.pop("method", "FK")

        traces = Stream(self.trace_list)
        common_start = max(tr.stats.starttime for tr in traces)
        common_end = min(tr.stats.endtime for tr in traces)
        traces.trim(starttime=common_start, endtime=common_end, pad=True, fill_value=0)

        if self.utc_start is not None:

            stime = self.utc_start
        else:
            stime = traces[0].stats.starttime

        if self.utc_end is not None:

            etime = self.utc_end
        else:
            etime = traces[0].stats.endtime

        try:

            print("FK window: ", stime, etime)

            traces_fk = traces.copy()
            traces_fk.trim(starttime=stime, endtime=etime)
            selection = MseedUtil.filter_inventory_by_stream(traces, self.inventory)
            wavenumber = array_analysis.array()
            self.relpower, self.abspower, self.AZ, self.Slowness, self.T = wavenumber.FK(traces_fk, selection, stime, etime,
                           self.fmin, self.fmax, self.smax, self.slow_grid, self.timewindow, self.overlap)

            # --- Create grid layout with reserved space for colorbar ---
            self.fig_fk = plt.figure(figsize=(9, 6))
            #self.fig_fk.canvas.mpl_connect("button_press_event", self._on_fk_doubleclick)
            self.fig_fk.canvas.mpl_connect('key_press_event', self._on_fk_key_press)
            gs = gridspec.GridSpec(3, 2, width_ratios=[35, 1], height_ratios=[1, 1, 1], hspace=0.0,
                                   wspace=0.02)

            # Create subplots
            ax0 = self.fig_fk.add_subplot(gs[0, 0])
            ax1 = self.fig_fk.add_subplot(gs[1, 0], sharex=ax0)
            ax2 = self.fig_fk.add_subplot(gs[2, 0], sharex=ax0)
            ax_cbar = self.fig_fk.add_subplot(gs[:, 1])  # colorbar takes all rows

            # Scatter plots
            sc0 = ax0.scatter(self.T, self.relpower, c=self.relpower, cmap='rainbow', s=20)
            sc1 = ax1.scatter(self.T, self.Slowness, c=self.relpower, cmap='rainbow', s=20)
            sc2 = ax2.scatter(self.T, self.AZ, c=self.relpower, cmap='rainbow', s=20)

            # Labels and formatting
            ax0.set_ylabel("Rel. Power")
            ax1.set_ylabel("Slowness\n(s/km)")
            ax2.set_ylabel("BackAzimuth")
            ax2.set_xlabel("Time (UTC)")
            ax0.set_title("FK Analysis - Relative Power")

            formatter = mdt.DateFormatter('%H:%M:%S')
            ax2.xaxis.set_major_formatter(formatter)
            ax2.tick_params(axis='x', rotation=0)

            # Add colorbar
            cbar = self.fig_fk.colorbar(sc2, cax=ax_cbar)
            cbar.set_label("Relative Power")

            plt.tight_layout()
            cid = self.fig_fk.canvas.mpl_connect("key_press_event", self._on_key_press)

            if self.plot_config["show_help"]:
                self._print_fk_help()

            # Poll until the figure is closed
            def on_close(event):
                pass  # nothing needed, just let it close

            self.fig_fk.canvas.mpl_connect("close_event", on_close)
            self.fig_fk.canvas.mpl_disconnect(cid)
            plt.show(block=False)  # non-blocking, return immediately to run()
        except:
            print("Cannot compute fk analysis, please review the inventory and parameter values")


    def _on_fk_key_press(self, event):
        """FK window keys (1-6 method, e slowness map); the prompt line is shown again after."""
        try:
            self._on_fk_key_press_inner(event)
        finally:
            self._reprompt()

    def _on_fk_key_press_inner(self, event):

        method_map = {
            '1': "FK",
            '2': "CAPON",
            '3': "MTP.COHERENCE",
            '4': "MUSIC",
            '5': "MUSIC_2_signals",
            '6': "MUSIC_3_signals"
        }

        """Handle key presses for pick management."""
        key = event.key.lower() if event.key else ''

        if key in method_map:
            self.method_beam = method_map[event.key]
            print(f"[INFO] Method selected: {self.method_beam}")
            return

        if key == 'e':
            self._exit = False
            xdata = event.xdata
            if xdata is None:
                return

            try:
                time_clicked = mdt.num2date(xdata).replace(tzinfo=None)
                print(f"[INFO] Double-clicked time: {time_clicked.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
            except Exception as e:
                print(f"[ERROR] Failed to convert time: {e}")
                return

            try:
                traces = Stream(self.trace_list)
                traces_slow = traces.copy()
                selection = MseedUtil.filter_inventory_by_stream(traces_slow, self.inventory)
                wavenumber = array_analysis.array()

                if self.method_beam in ["FK", "CAPON", "MTP.COHERENCE"]:
                    Z, Sxpow, Sypow, coord = wavenumber.FKCoherence(
                        traces, selection, xdata, self.fmin, self.fmax, self.smax, self.timewindow,
                        self.slow_grid, self.method_beam)

                elif self.method_beam == "MUSIC":
                    n_signals = 1
                    Z, Sxpow, Sypow, coord = wavenumber.run_music(
                        traces, selection, xdata, self.fmin, self.fmax,
                        self.smax, self.timewindow, self.slow_grid, n_signals)

                elif self.method_beam == "MUSIC_2_signals":
                    n_signals = 2
                    Z, Sxpow, Sypow, coord = wavenumber.run_music(
                        traces, selection, xdata, self.fmin, self.fmax,
                        self.smax, self.timewindow, self.slow_grid, n_signals)

                elif self.method_beam == "MUSIC_3_signals":
                    n_signals = 3
                    Z, Sxpow, Sypow, coord = wavenumber.run_music(
                        traces, selection, xdata, self.fmin, self.fmax,
                        self.smax, self.timewindow, self.slow_grid, n_signals)

                backacimuth = wavenumber.azimuth2mathangle(np.arctan2(Sypow, Sxpow) * 180 / np.pi)
                slowness = np.hypot(Sxpow, Sypow)

                Sx = np.arange(-1 * self.smax, self.smax, self.slow_grid)[np.newaxis]
                nx = len(Sx[0])
                x = y = np.linspace(-1 * self.smax, self.smax, nx)
                X, Y = np.meshgrid(x, y)

                info_text = (
                    f"Time: {time_clicked.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"Slowness: {slowness[0]:.2f} s/km\n"
                    f"Azimuth: {backacimuth[0]:.2f}°\n"
                    f"Power: {np.max(Z):.2f}")
                print(info_text)

                if self.method_beam == "FK":
                    clabel = "FK Normalized Power"
                elif self.method_beam == "CAPON":
                    clabel = "CAPON Power"
                elif self.method_beam == "MTP.COHERENCE":
                    clabel = "Multitaper Magnitude Coherence"
                elif (self.method_beam == "MUSIC" or self.method_beam == "MUSIC_2_signals" or
                          self.method_beam == "MUSIC_3_signals"):
                    clabel = "MUSIC Pseudospectrum"

                self.fig_slow_map, ax_slow = plt.subplots(figsize=(8, 5))
                contour = ax_slow.contourf(X, Y, Z, cmap="rainbow", levels=50)
                ax_slow.set_xlabel("Sx (s/km)")
                ax_slow.set_ylabel("Sy (s/km)")
                ax_slow.text(
                    0.02, 0.98, info_text,
                    transform=ax_slow.transAxes,
                    ha="left", va="top",
                    fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8)
                )

                cbar = plt.colorbar(contour, ax=ax_slow)
                cbar.set_label(clabel)
                plt.tight_layout()
                #cid = self.fig_slow_map.canvas.mpl_connect("key_press_event", self._on_key_press)
                plt.show(block=False)
            except Exception as e:
                print(f"[ERROR] Could not compute or plot FK coherence: {e}")

    def _restore_state(self):
        self._load_picks_from_headers()
        self._redraw_picks()
        self._redraw_all_reference_lines()

    def _load_picks_from_headers(self):
        """Load picks from tr.stats.picks inside self.picks."""
        for tr in self.trace_list:
            if not hasattr(tr.stats, "picks"):
                continue
            for p in tr.stats.picks:
                ts = p.get("time")
                phase = p.get("phase", "?")
                amp = p.get("amplitude", float("nan"))
                pol = p.get("polarity", "?")
                if ts is None:
                    continue
                pick_time = UTCDateTime(ts).datetime
                if tr.id not in self.picks:
                    self.picks[tr.id] = []
                # Evitar duplicados
                already = any(abs((pt - pick_time).total_seconds()) < 1e-4
                              for pt, *_ in self.picks[tr.id])
                if not already:
                    self.picks[tr.id].append((pick_time, phase, amp, pol))

    def __on_enter_axes(self, event):
        ax = event.inaxes
        try:
            self.__selected_ax_index = list(self.axs).index(ax)
        except:
            self.__selected_ax_index = -1

        for selector in self.__selector.values():
            selector.set_visible(False)
            selector.clear()
            selector.clear_subplot()
            selector.new_axes(ax)
            selector.update_background(event)
            selector.set_sub_axes(self.axs)

    def _register_span_selector(self):
        """
        Use ExtendSpanSelector and route selections through __on_span_select.
        """

        def on_select(xmin, xmax):
            print(f"[DEBUG] on_select triggered — current ax idx: {self.__selected_ax_index}")
            print("Selection occurred:", xmin, xmax)
            utc_start = UTCDateTime(mdt.num2date(xmin))
            utc_end = UTCDateTime(mdt.num2date(xmax))
            print(f"[INFO] Selected time window: {utc_start} to {utc_end}")

            # Clear previous vertical lines and labels
            for ax in self.axs:
                lines_to_remove = [
                    line for line in ax.lines
                    if line.get_linestyle() == '--' and line.get_color() == 'blue'
                ]
                for line in lines_to_remove:
                    line.remove()

                texts_to_remove = [
                    txt for txt in ax.texts
                    if txt.get_text() in ('Start', 'End')
                ]
                for txt in texts_to_remove:
                    txt.remove()

            # Store in trace headers
            # if hasattr(self, "displayed_traces"):
            #     for tr in self.displayed_traces:
            #         tr.stats.references = [utc_start, utc_end]
            self.utc_start = utc_start
            self.utc_end = utc_end
            # Visual feedback
            for ax in self.axs:
                ax.axvline(x=xmin, color='blue', linestyle='--', alpha=0.5)
                ax.axvline(x=xmax, color='blue', linestyle='--', alpha=0.5)
            self.axs[0].text(xmin, self.axs[0].get_ylim()[1] * 0.95, 'Start', color='blue', fontsize=8,
                        ha='left', va='top', bbox=dict(fc='white', alpha=0.6))
            self.axs[0].text(xmax, self.axs[0].get_ylim()[1] * 0.95, 'End', color='blue', fontsize=8,
                        ha='right', va='top', bbox=dict(fc='white', alpha=0.6))

            self.fig.canvas.draw_idle()

        # Make sure self.axs is a flat list
        axs = list(self.axs) if isinstance(self.axs, (list, np.ndarray)) else [self.axs]

        self._span_selector = ExtendSpanSelector(
            axs[0],
            onselect=on_select,
            direction="horizontal",
            useblit=False,
            minspan=0.1,
            props=dict(alpha=0.2, facecolor='blue'),
            button=MouseButton.RIGHT,
            sharex=True
        )
        self._span_selector.set_sub_axes(axs)

    def plot_particle_motion(self, z, n, e):

        z_data = z.data - np.mean(z.data)
        n_data = n.data - np.mean(n.data)
        e_data = e.data - np.mean(e.data)

        st = Stream(traces=[z.copy(), n.copy(), e.copy()])
        azimuth, incidence, rect, plan = flinn(st)

        max_val = max(np.max(np.abs(z_data)), np.max(np.abs(n_data)), np.max(np.abs(e_data)))
        lim = 1.05 * max_val
        #incidence = 90 - incidence
        # Plot
        self.fig_part, axs = plt.subplots(2, 2, figsize=(8, 6))
        self.fig_part.suptitle(f"Particle Motion: {z.stats.station}", fontsize=12)

        # --- Z vs N ---
        axs[0, 0].plot(n_data, z_data, linewidth=0.5)
        axs[0, 0].set_xlabel("Radial / North")
        axs[0, 0].set_ylabel("Vertical")
        axs[0, 0].set_xlim(-lim, lim)
        axs[0, 0].set_ylim(-lim, lim)
        axs[0, 0].grid(True, which="both", ls="-", color='grey', alpha=0.4)

        # Incidence angle line
        inc_rad = np.radians(incidence)
        axs[0, 0].plot([0, np.cos(inc_rad) * lim], [0, np.sin(inc_rad) * lim], 'k--', linewidth=0.8)
        axs[0, 0].text(0.05 * lim, 0.9 * lim, f"Inc: {incidence:.1f}°", color='blue', fontsize=9, weight='bold')

        # --- Z vs E ---
        axs[0, 1].plot(e_data, z_data, linewidth=0.5)
        axs[0, 1].set_xlabel("Transversal / East")
        axs[0, 1].set_ylabel("Vertical")
        axs[0, 1].set_xlim(-lim, lim)
        axs[0, 1].set_ylim(-lim, lim)
        axs[0, 1].grid(True, which="both", ls="-", color='grey', alpha=0.4)
        # Add in Z–E panel
        axs[0, 1].plot([0, np.cos(inc_rad) * lim], [0, np.sin(inc_rad) * lim], 'k--', linewidth=0.8)
        axs[0, 1].text(0.05 * lim, 0.9 * lim,
                       f"Inc: {incidence:.1f}°", color='blue', fontsize=9, weight='bold')

        # --- N vs E ---
        axs[1, 0].plot(e_data, n_data, linewidth=0.5)
        axs[1, 0].set_xlabel("Transversal / East")
        axs[1, 0].set_ylabel("Radial / North")
        axs[1, 0].set_xlim(-lim, lim)
        axs[1, 0].set_ylim(-lim, lim)
        axs[1, 0].grid(True, which="both", ls="-", color='grey', alpha=0.4)

        # Add azimuth arrow
        az_rad = np.radians(azimuth)
        arrow_len = lim * 0.8
        axs[1, 0].arrow(0, 0,
                        arrow_len * np.sin(az_rad),
                        arrow_len * np.cos(az_rad),
                        width=0.01 * lim, head_width=0.05 * lim,
                        color='red', edgecolor='black', length_includes_head=True)
        axs[1, 0].text(0.05 * lim, 0.9 * lim, f"Az: {azimuth:.1f}°", color='red', fontsize=9, weight='bold')

        # --- Info box ---
        axs[1, 1].axis("off")
        summary = (f"Azimuth:         {azimuth:.2f}°\n" f"Incidence:       {incidence:.2f}°\n"
                   f"Rectilinearity:  {rect:.2f}\n" f"Planarity:       {plan:.2f}")

        axs[1, 1].text(0.05, 0.6, summary, fontsize=10, va="center", ha="left")

        plt.tight_layout()
        def on_close(event):
            pass  # nothing needed, just let it close

        self.fig_part.canvas.mpl_connect("close_event", on_close)
        plt.show(block=False)  # non-blocking, return immediately to run()

    def clear_plot(self):
        if self.fig:
            plt.close(self.fig)
            self.fig = None

    def restore_original(self):
        """Replace trace_list with a fresh copy of the traces as originally loaded,
        keeping the references placed so far (also those set on rotated channels)."""

        current_ids = {tr.id for tr in self.trace_list}
        orig_ids = {tr.id for tr in self.original_traces}

        def station_key(tr):
            return (tr.stats.network, tr.stats.station, tr.stats.location)

        # 1) Collect current references
        refs_by_id = {}  # channels that still exist in the originals
        refs_by_station = {}  # renamed channels (e.g. after rotate)
        for tr in self.trace_list:
            refs = getattr(tr.stats, "references", None)
            if not refs:
                continue
            if tr.id in orig_ids:
                refs_by_id.setdefault(tr.id, []).extend(refs)
            else:
                refs_by_station.setdefault(station_key(tr), []).extend(refs)

        # 2) Fresh copies of the pristine traces
        restored = [tr.copy() for tr in self.original_traces]

        # 3) Re-attach references (without duplicates)
        for tr in restored:
            new_refs = list(refs_by_id.get(tr.id, []))
            if tr.id not in current_ids:
                # channel renamed away by rotate: inherit the station-level references
                new_refs += refs_by_station.get(station_key(tr), [])
            if not new_refs:
                continue
            current = list(getattr(tr.stats, "references", []))
            for ref in new_refs:
                if ref not in current:
                    current.append(ref)
            tr.stats.references = current

        self.trace_list = restored
        self.current_page = 0
        self.clear_plot()

    def _clear_hover_style(self):
        """Remove hover style from previously hovered pick, if any."""
        if self._hover:
            _, line, label, _ = self._hover
            # restore default style (event colour if the pick belongs to an event)
            try:
                line.set_color(getattr(line, "_surfq_meta", {}).get("color", 'r'))
                line.set_linewidth(1.0)
            except Exception:
                pass
            try:
                # restore original label box
                label.set_bbox(dict(boxstyle='round,pad=0.2', fc='white', ec='black', alpha=0.6))
            except Exception:
                pass
            self._hover = None

    def _on_mouse_move(self, event):
        """Highlight the pick under the cursor (within pixel tolerance)."""
        if event.inaxes not in getattr(self, "axs", []) or event.x is None:
            # moved outside axes—clear any hover
            if self._hover:
                self._clear_hover_style()
                self.fig.canvas.draw_idle()
            return

        ax = event.inaxes
        hovered = None
        min_dist = self._hover_tol_px + 1  # strict less-than

        # Check only picks in this axes
        for trace_id, items in self.pick_lines.items():
            for line, label in items:
                if not line.get_visible() or line.axes is not ax:
                    continue
                try:
                    # vertical line: its xdata is constant
                    xdata = line.get_xdata()
                    if not xdata:
                        continue
                    x_val = xdata[0]
                    # transform to display (pixel) coords
                    xpix = ax.transData.transform((x_val, 0))[0]
                    dist = abs(event.x - xpix)
                    if dist < min_dist:
                        meta = getattr(line, "_surfq_meta", {})
                        pick_time = meta.get("pick_time", None)
                        hovered = (trace_id, line, label, pick_time)
                        min_dist = dist
                except Exception:
                    continue

        # Update hover styling if changed
        if hovered != self._hover:
            self._clear_hover_style()
            self._hover = hovered
            if hovered:
                _, line, label, _ = hovered
                try:
                    line.set_color('orange')
                    line.set_linewidth(1.8)
                except Exception:
                    pass
                try:
                    label.set_bbox(dict(boxstyle='round,pad=0.2', fc='yellow', ec='black', alpha=0.8))
                except Exception:
                    pass
            self.fig.canvas.draw_idle()

    def _delete_pick(self, trace_id, pick_time):
        """Delete a pick (by trace_id and exact pick_time) from UI and state."""
        # 1) Remove from self.picks (in-memory)
        plist = self.picks.get(trace_id, [])
        new_plist = [p for p in plist if abs((p[0] - pick_time).total_seconds()) >= 1e-3]
        if new_plist:
            self.picks[trace_id] = new_plist
        else:
            self.picks.pop(trace_id, None)

        # 2) Remove from trace.stats.picks (persistent in headers)
        ts = UTCDateTime(pick_time).timestamp
        removed = []
        for tr in self.trace_list:
            if tr.id == trace_id and hasattr(tr.stats, "picks"):
                removed += [(tr.stats.station, p) for p in tr.stats.picks
                            if abs(p.get("time", -1e12) - ts) < 1e-3]
                tr.stats.picks = [p for p in tr.stats.picks if abs(p.get("time", -1e12) - ts) >= 1e-3]
                if not tr.stats.picks:
                    del tr.stats.picks

        # an S pick without component is shown on every horizontal of the station:
        # deleting it on one channel deletes it on all of them
        shared = {self._pick_key(sta, p) for sta, p in removed if p.get("station_pick")}
        if shared:
            for tr in self.trace_list:
                if tr.id == trace_id or not getattr(tr.stats, "picks", None):
                    continue
                gone_here = [p for p in tr.stats.picks if p.get("station_pick")
                             and self._pick_key(tr.stats.station, p) in shared]
                if not gone_here:
                    continue
                tr.stats.picks = [p for p in tr.stats.picks if p not in gone_here]
                if not tr.stats.picks:
                    del tr.stats.picks
                for p in gone_here:
                    pt = UTCDateTime(p["time"]).datetime
                    self.picks[tr.id] = [q for q in self.picks.get(tr.id, [])
                                         if abs((q[0] - pt).total_seconds()) >= 1e-3]
                    if not self.picks[tr.id]:
                        self.picks.pop(tr.id, None)
                    keep_lines = []
                    for line, label in self.pick_lines.get(tr.id, []):
                        lt = getattr(line, "_surfq_meta", {}).get("pick_time")
                        if lt is not None and abs((lt - pt).total_seconds()) < 1e-3:
                            for artist in (line, label):
                                try:
                                    artist.remove()
                                except Exception:
                                    pass
                        else:
                            keep_lines.append((line, label))
                    if keep_lines:
                        self.pick_lines[tr.id] = keep_lines
                    else:
                        self.pick_lines.pop(tr.id, None)
                    self._pick_event.pop((tr.id, round(p["time"], 3)), None)
        # the same pick kept aside for a trace no longer shown (would come back on saving)
        gone = {self._pick_key(sta, p) for sta, p in removed}
        self._pick_archive = [a for a in self._pick_archive
                              if self._pick_key(a["station"], a["entry"]) not in gone]
        self._pick_event.pop((trace_id, round(ts, 3)), None)

        # 3) Remove artists and clean pick_lines
        items = self.pick_lines.get(trace_id, [])
        keep = []
        for line, label in items:
            meta = getattr(line, "_surfq_meta", {})
            mt = meta.get("pick_time")
            if mt is not None and abs((mt - pick_time).total_seconds()) < 1e-3:
                try:
                    line.remove()
                except Exception:
                    pass
                try:
                    label.remove()
                except Exception:
                    pass
            else:
                keep.append((line, label))
        if keep:
            self.pick_lines[trace_id] = keep
        else:
            self.pick_lines.pop(trace_id, None)

        # 4) Housekeeping
        if self.current_pick and self.current_pick == (trace_id, pick_time):
            self.current_pick = None
        if self.events:
            self._refresh_events()  # counts; an event left without picks is removed
            self._draw_events()
        csv_path = self.plot_config.get("pick_output_file")

        if csv_path:
            self.write_isp_table_manual(csv_path)

        self._clear_hover_style()
        if self.fig is not None:
            if self.plot_config["show_info_picks"]:
                self._update_info_box()
            self.fig.canvas.draw_idle()
        self._refresh_tf_views()

    # ==================================================================
    #  PICK FILE IMPORT (single or multi-event) AND EVENT DISPLAY
    # ==================================================================
    # no blue (traces) and no red (picks without event)
    EVENT_COLORS = ("tab:purple", "tab:green", "tab:brown", "tab:pink",
                    "tab:olive", "tab:cyan", "black", "tab:gray")

    _PICK_COLUMNS = {
        "station": ["Station_name", "Station", "STA"],
        "component": ["Component", "CHA", "Channel"],
        "phase": ["P_phase_descriptor", "Phase", "PHASE"],
        "first_motion": ["First_Motion", "FM", "Polarity"],
        "date": ["Date", "YYYYMMDD"],
        "hour_min": ["Hour_min", "Hourmin", "HHMM"],
        "seconds": ["Seconds", "SS", "Sec", "SEC"],
        "amplitude": ["Amplitude", "AMP"],
    }

    @staticmethod
    def _split_pick_blocks(text):
        """
        Split a pick file into blocks. A block ends at a blank line or at a line
        starting with 'Event' (Event_1, Event 1, EVENT...).

        Returns (blocks, explicit): blocks is a list of (event_label or None,
        event_line or None, [lines]); explicit is True when the file contains
        'Event' lines. A block without header line reuses the previous header.
        """
        import re
        event_re = re.compile(r"^\s*event", re.IGNORECASE)
        blocks, cur, label, ev_line, explicit = [], [], None, None, False

        def flush():
            nonlocal cur
            if [ln for ln in cur if ln.strip()]:
                blocks.append((label, ev_line, cur))
            cur = []

        for ln in text.splitlines():
            if event_re.match(ln):
                flush()
                explicit = True
                tok = ln.split()
                label = " ".join(tok[:2]) if tok[0].lower() == "event" and len(tok) > 1 else tok[0]
                ev_line = ln.rstrip()
            elif not ln.strip():
                if [x for x in cur if x.strip()]:  # end of a block (blank right after 'Event' is ignored)
                    flush()
                    if explicit:
                        label, ev_line = None, None
            else:
                cur.append(ln)
        flush()
        return blocks, explicit

    @staticmethod
    def _fix_gau_header(h, r):
        """Old ISP format: header without the GAU column but data rows with a GAU
        token before Err (one token more than the header). Add the column name.
        h, r: header and first row as lists of values."""
        if "GAU" in h or "Err" not in h or len(r) != len(h) + 1:
            return h
        i = h.index("Err")
        if r[i].upper() != "GAU":
            return h
        return h[:i] + ["GAU"] + h[i:]

    @staticmethod
    def _row_time(datestr, hhmm, sec):
        """Date as YYYYMMDD or YYYY-MM-DD, Hour_min as HHMM (or HMM), Seconds as float."""
        import re
        d = re.sub(r"\D", "", str(datestr).strip())
        hm = re.sub(r"\D", "", str(hhmm).split(".")[0]).zfill(4)
        sec = float(sec)
        s_int = int(sec)
        us = int(round((sec - s_int) * 1_000_000))
        if us >= 1_000_000:
            s_int, us = s_int + 1, us - 1_000_000
        t = UTCDateTime(int(d[:4]), int(d[4:6]), int(d[6:8]), int(hm[:-2]), int(hm[-2:]))
        return t + s_int + us * 1e-6

    HORIZONTAL_COMPONENTS = ("N", "E", "1", "2", "X", "Y", "R", "T")

    def _station_pick_targets(self, sta, comp, phase, time, traces=None):
        """
        Traces that show a pick. An S pick without component ('?', as in REAL /
        ISP nll_input files) belongs to the station: it is shown on every horizontal
        channel of the station (N/E, OBS 1/2 or X/Y, R/T) that contains its time.
        Any other pick: the single trace chosen by _match_trace.
        Returns (list of traces, shared) - shared=True when it is a station pick.
        """
        unknown = (comp or "?").strip() in ("", "?")
        if unknown and str(phase or "").upper().startswith("S"):
            pool = self.trace_list if traces is None else traces
            t = UTCDateTime(time)
            horiz = [tr for tr in pool
                     if tr.stats.station == sta
                     and tr.stats.channel[-1:].upper() in self.HORIZONTAL_COMPONENTS
                     and tr.stats.starttime - 1.0 <= t <= tr.stats.endtime + 1.0]
            if horiz:
                return horiz, True
        match = self._match_trace(sta, comp, phase, traces=traces, time=time)
        return ([match] if match is not None else []), False

    def _match_trace(self, sta, comp, phase="?", traces=None, fallback=True, time=None):
        """
        Trace for a pick of station 'sta' (only traces that contain 'time', when given:
        a pick of another day is not drawn on today's trace, it is kept in the file):
          1) same channel, 2) same component letter,
          3) component unknown ('?', ISP files) or not found: by phase,
             P -> vertical (Z), S -> horizontal (N/E/1/2/R/T),
          4) any trace of the station (if fallback).
        """
        pool = self.trace_list if traces is None else traces
        same_sta = [tr for tr in pool if getattr(tr.stats, "station", "") == sta]
        if time is not None:
            t = UTCDateTime(time)
            same_sta = [tr for tr in same_sta
                        if tr.stats.starttime - 1.0 <= t <= tr.stats.endtime + 1.0]
        if not same_sta:
            return None
        for tr in same_sta:
            if tr.stats.channel == comp:
                return tr
        letter = (comp or "")[-1:].upper()
        if letter and letter != "?":
            for tr in same_sta:
                if tr.stats.channel[-1:].upper() == letter:
                    return tr
        ph = str(phase or "?").upper()
        wanted = ("Z",) if ph.startswith("P") else ("N", "E", "1", "2", "R", "T") if ph.startswith("S") else ()
        for w in wanted:
            for tr in same_sta:
                if tr.stats.channel[-1:].upper() == w:
                    return tr
        return same_sta[0] if fallback else None

    @staticmethod
    def _to_float(value, default=float("nan")):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    # warn when this many events / picks are drawn (big files are slow)
    MAX_EVENTS_WARN = 200
    MAX_PICKS_WARN = 5000
    MAX_ROW_WARNINGS = 10  # per-row warnings printed, the rest only counted

    def _pick_time_window(self, start=None, end=None, use_traces=True):
        """
        (tmin, tmax) of the picks to load: the span of the loaded traces
        (min starttime, max endtime), narrowed by start / end if given.
        None means open on that side.
        """
        tmin = tmax = None
        if use_traces and self.trace_list:
            tmin = min(tr.stats.starttime for tr in self.trace_list) - 1.0
            tmax = max(tr.stats.endtime for tr in self.trace_list) + 1.0
        if start is not None:
            start = UTCDateTime(start)
            tmin = start if tmin is None else max(tmin, start)
        if end is not None:
            end = UTCDateTime(end)
            tmax = end if tmax is None else min(tmax, end)
        return tmin, tmax

    def import_nlloc_obs(self, input_file: str, delimiter=r"\s+", start=None, end=None,
                         use_traces=True):
        """
        Load picks from an ISP/CSV-like phase table with headers, e.g.
          Station_name Instrument Component P_phase_onset P_phase_descriptor First_Motion
          Date Hour_min Seconds Err ErrMag Coda_duration Amplitude Period
        or the ISP/NLLoc input (Hourmin ... Seconds GAU Err ...).

        Single or MULTI-EVENT files. Events are separated by blank lines (ISP
        nll_input) or by blank lines plus 'Event_X' lines (coincidence trigger);
        each block may repeat the header. Every event is drawn as a vertical line
        with a label, and its picks get the same colour.

        Nothing of the file is lost when picks are later added or deleted:
          - the column layout, delimiter and event separators are remembered and
            the file is written back in the same format,
          - picks of stations that are not loaded are kept and written back
            in their event,
          - each pick keeps its original row (error, coda, period...).
        S-wave polarity on import: '+'->'U', '-'->'D'  (P keeps U/D/?)

        Time window: only picks between the start of the first loaded trace and
        the end of the last one are loaded (use_traces=False: no limit), narrowed
        by start / end (UTCDateTime or ISO string). An event is loaded when any
        of its picks is inside. The rest is not drawn but kept, and written back
        when the pick file is saved.
        """
        if not os.path.isfile(input_file):
            print(f"[ERROR] File not found: {input_file}")
            return
        self._set_output_target(input_file, "NLLOC_OBS")

        try:
            with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except Exception as e:
            print(f"[ERROR] Could not read pick file: {e}")
            return

        blocks, explicit = self._split_pick_blocks(text)
        if not blocks:
            print(f"[INFO] No picks in '{input_file}'.")
            return

        # delimiter: whitespace (default) or the one given (e.g. load_picks --delim ,)
        import re
        whitespace = delimiter in (None, "", r"\s+", " ", "\t")
        if whitespace:
            def split(line):
                return line.split()
        else:
            def split(line):
                return [x.strip() for x in re.split(delimiter, line.strip())]
        # Blocks are events when the file has 'Event' lines (only those blocks),
        # or when it has several blank-line separated blocks (ISP multi-event).
        multi = explicit or len(blocks) > 1

        tmin, tmax = self._pick_time_window(start, end, use_traces)

        def in_window(t):
            return (tmin is None or t >= tmin) and (tmax is None or t <= tmax)

        new_events, unassociated_extra = [], []
        hidden_events, hidden_free = [], []
        added = duplicated = unmatched = skipped = 0
        n_event = 0  # events read (loaded + outside the window): Event_N labels
        header = None
        cols = None

        def col(raw, key):
            for name in self._PICK_COLUMNS[key]:
                if name in raw:
                    return raw[name]
            return None

        for n_block, (label, ev_line, lines) in enumerate(blocks, start=1):
            first = split(lines[0])
            if any(name in first for name in self._PICK_COLUMNS["station"]):
                body = lines[1:]
                cols = first
                if body:
                    cols = self._fix_gau_header(cols, split(body[0]))
                if self._pick_layout is None or n_block == 1:
                    if not whitespace and len(delimiter) == 1:
                        out_delim = delimiter  # e.g. ',' or ';' -> written back the same way
                    else:
                        out_delim = "\t" if "\t" in lines[0] else " "
                    self._pick_layout = {"columns": cols, "delim": out_delim,
                                         "style": "event_lines" if explicit else ("blank" if multi else "single")}
            elif cols is not None:
                body = lines
            else:
                print(f"[WARN] Block {n_block} has no header line, skipped.")
                continue
            missing = [k for k in self._PICK_COLUMNS if k != "amplitude"
                       and not any(name in cols for name in self._PICK_COLUMNS[k])]
            if missing:
                print(f"[WARN] Block {n_block}: missing required columns {missing}, skipped.")
                continue

            is_event = multi and (label is not None or not explicit)
            parsed = []  # (sta, comp, phase, pol_ui, t, entry) of the block

            for line in body:
                toks = split(line)
                if not toks:
                    continue
                if len(toks) != len(cols):
                    skipped += 1
                    if skipped <= self.MAX_ROW_WARNINGS:
                        print(f"[WARN] Row skipped ({len(toks)} values, {len(cols)} columns): {line.strip()}")
                    continue
                raw = dict(zip(cols, toks))
                try:
                    sta = col(raw, "station").strip()
                    comp = col(raw, "component").strip()
                    phase = col(raw, "phase").strip().upper()
                    fm_up = col(raw, "first_motion").strip().upper()
                    t = self._row_time(col(raw, "date"), col(raw, "hour_min"), col(raw, "seconds"))
                except Exception as e:
                    skipped += 1
                    if skipped <= self.MAX_ROW_WARNINGS:
                        print(f"[WARN] Row skipped: {e}")
                    continue

                if phase.startswith("S"):
                    pol_ui = {"+": "U", "-": "D"}.get(fm_up, fm_up if fm_up in ("U", "D", "?") else "?")
                else:
                    pol_ui = fm_up if fm_up in ("U", "D", "?") else "?"
                # numeric pick error: 'Err' in ISP files (GAU column), 'ErrMag' in SurfQuake files
                err = raw.get("ErrMag") if "ErrMag" in raw else raw.get("Err")
                entry = {"time": t.timestamp, "phase": phase, "polarity": pol_ui,
                         "amplitude": self._to_float(col(raw, "amplitude")),
                         "err": self._to_float(err, 0.0),
                         "coda": self._to_float(raw.get("Coda_duration"), 0.0),
                         "period": self._to_float(raw.get("Period"), 0.0),
                         "raw": raw}  # original row, written back unchanged
                self._pick_order.setdefault(self._pick_key(sta, entry), len(self._pick_order))
                parsed.append((sta, comp, phase, pol_ui, t, entry))

            if is_event:
                n_event += 1
                ev_label = label or f"Event_{n_event}"
                if parsed and not any(in_window(r[4]) for r in parsed):
                    # whole event outside the time window: kept, not drawn
                    times = [r[4] for r in parsed if r[2].startswith("P")] or [r[4] for r in parsed]
                    hidden_events.append({"label": ev_label, "line": ev_line,
                                          "time": UTCDateTime(sum(t.timestamp for t in times) / len(times)),
                                          "rows": [(r[0], r[1], r[5]) for r in parsed]})
                    continue
                ev = {"label": ev_label, "line": ev_line,
                      "picks": [], "stations": set(), "entries": [], "extra": []}
                new_events.append(ev)

            for sta, comp, phase, pol_ui, t, entry in parsed:
                if not is_event and not in_window(t):
                    hidden_free.append((sta, comp, entry))  # outside the time window: kept, not drawn
                    continue
                if is_event:
                    ev["picks"].append((t, phase))
                    ev["stations"].add(sta)

                targets, shared = self._station_pick_targets(sta, comp, phase, t)
                if not targets:
                    # station not loaded (or no data at that time): keep the row, it is written back
                    unmatched += 1
                    extra = {"id": f"..{sta}.{comp}", "station": sta, "channel": comp, "entry": entry}
                    (ev["extra"] if is_event else unassociated_extra).append(extra)
                    continue
                if shared:
                    entry["station_pick"] = True  # shown on all horizontals, written once

                new_here = False
                for match in targets:
                    if not hasattr(match.stats, "picks"):
                        match.stats.picks = []
                    existing = next((p for p in match.stats.picks
                                     if abs(p.get("time", -1e12) - t.timestamp) < 1e-3
                                     and str(p.get("phase", "")).upper() == phase), None)
                    if existing is not None:
                        if is_event and not existing.get("event"):
                            ev["entries"].append(existing)  # an already loaded pick can belong to this event
                        continue
                    copy = dict(entry) if shared else entry  # one entry per trace
                    if is_event:
                        ev["entries"].append(copy)  # 'event' label set once the event is final
                    match.stats.picks.append(copy)
                    self.picks.setdefault(match.id, []).append((t.datetime, phase, entry["amplitude"], pol_ui))
                    new_here = True
                if new_here:
                    added += 1
                else:
                    duplicated += 1

        # Event time = centroid of the P picks (all picks if there is no P)
        for ev in new_events:
            if not ev["picks"]:
                continue
            times = [t for t, ph in ev["picks"] if ph.startswith("P")] or [t for t, _ in ev["picks"]]
            ev["time"] = UTCDateTime(sum(t.timestamp for t in times) / len(times))
            ev["first"] = min(t for t, _ in ev["picks"])
            ev["last"] = max(t for t, _ in ev["picks"])

            # Same event already loaded (file imported twice): reuse it
            same = next((e for e in self.events if abs(e["time"] - ev["time"]) < 1e-3
                         and e["label"].split("#")[0] == ev["label"]), None)
            if same is None:
                # unique label (two files can both have 'Event_1')
                base, used, k = ev["label"], {e["label"] for e in self.events}, 2
                while ev["label"] in used:
                    ev["label"] = f"{base}#{k}"
                    k += 1
                ev["color"] = self.EVENT_COLORS[self._event_color_n % len(self.EVENT_COLORS)]
                self._event_color_n += 1
                self.events.append(ev)
                same = ev
                for extra in ev["extra"]:  # rows of stations not loaded, kept with their event
                    extra["entry"]["event"] = same["label"]
                    self._pick_archive.append(extra)
            for entry in ev.pop("entries"):
                entry["event"] = same["label"]
            ev.pop("extra", None)
            ev.pop("picks", None)
            ev.pop("stations", None)
        # Events / picks outside the time window: kept to be written back
        used = {e["label"] for e in self.events} | {e["label"] for e in self._hidden_events}
        n_hidden = 0
        for ev in hidden_events:
            if any(abs(e["time"] - ev["time"]) < 1e-3 and e["label"].split("#")[0] == ev["label"]
                   for e in self.events + self._hidden_events):
                continue  # file imported twice
            base, k = ev["label"], 2
            while ev["label"] in used:
                ev["label"] = f"{base}#{k}"
                k += 1
            used.add(ev["label"])
            for _, _, entry in ev["rows"]:
                entry["event"] = ev["label"]
            self._hidden_events.append(ev)
            n_hidden += len(ev["rows"])
        hidden_keys = {self._pick_key(s, e) for s, _, e in self._hidden_free}
        for row in hidden_free:
            if self._pick_key(row[0], row[2]) not in hidden_keys:
                self._hidden_free.append(row)
                n_hidden += 1

        known = {self._pick_key(a["station"], a["entry"]) for a in self._pick_archive}
        for extra in unassociated_extra:
            if self._pick_key(extra["station"], extra["entry"]) not in known:
                self._pick_archive.append(extra)
        self.events.sort(key=lambda e: e["time"])
        self._refresh_events()

        if self.fig and getattr(self, "displayed_traces", None) and self.axs is not None:
            self._redraw_picks()
            if self.plot_config["show_info_picks"]:
                self._update_info_box()

        msg = f"[INFO] Imported {added} picks from '{input_file}'"
        extra_msg = []
        if duplicated:
            extra_msg.append(f"{duplicated} already loaded")
        if unmatched:
            extra_msg.append(f"{unmatched} of stations or times not loaded, kept in the file")
        if skipped:
            extra_msg.append(f"{skipped} unreadable")
        if n_hidden:
            n_ev = len(hidden_events)
            extra_msg.append(f"{n_hidden} outside the time window"
                             + (f" ({n_ev} event(s))" if n_ev else "") + ", kept in the file")
        print(msg + (f" ({', '.join(extra_msg)})." if extra_msg else "."))
        if tmin is not None or tmax is not None:
            fmt = lambda t: t.strftime("%Y-%m-%d %H:%M:%S") if t is not None else "..."
            print(f"[INFO] Time window: {fmt(tmin)} -> {fmt(tmax)}")
        if new_events:
            self.print_event_summary()
        n_picks = sum(len(getattr(tr.stats, "picks", []) or []) for tr in self.trace_list)
        if len(self.events) > self.MAX_EVENTS_WARN or n_picks > self.MAX_PICKS_WARN:
            print(f"[WARN] {len(self.events)} events and {n_picks} picks loaded: drawing and "
                  f"editing can be slow. Load a shorter span: "
                  f"load_picks --file <file> --start <time> --end <time>")

    def _all_pick_records(self):
        """
        Every pick, once: (station, channel, entry, trace_id or None, shown).
        Picks on the loaded traces first, then the ones kept aside (traces no
        longer in the list, stations not loaded).
        """
        records, seen = [], set()
        for tr in self.trace_list:
            for entry in getattr(tr.stats, "picks", []) or []:
                if entry.get("time") is None:
                    continue
                key = self._pick_key(tr.stats.station, entry)
                if key not in seen:
                    seen.add(key)
                    records.append((tr.stats.station, tr.stats.channel, entry, tr.id, True))
        for a in self._pick_archive:
            key = self._pick_key(a["station"], a["entry"])
            if key not in seen:
                seen.add(key)
                records.append((a["station"], a["channel"], a["entry"], None, False))
        return records

    def _refresh_events(self):
        """
        Recompute every event from the picks it has now (after adding, deleting,
        cutting...): number of picks, picks on loaded traces, stations, time span,
        and the pick -> event map used for colours. The event time (line) is kept.
        An event left without picks is removed.
        """
        if not self.events:
            self._pick_event = {}
            return
        stats = {e["label"]: {"times": [], "stations": set(), "matched": 0} for e in self.events}
        for station, _, entry, _, shown in self._all_pick_records():
            st = stats.get(entry.get("event"))
            if st is None:
                continue
            st["times"].append(entry["time"])
            st["stations"].add(station)
            st["matched"] += int(shown)

        kept = []
        for e in self.events:
            st = stats[e["label"]]
            if not st["times"]:
                print(f"[INFO] {e['label']} has no picks left and was removed.")
                continue
            e["n_picks"] = len(st["times"])
            e["matched"] = st["matched"]
            e["n_stations"] = len(st["stations"])
            e["first"] = UTCDateTime(min(st["times"]))
            e["last"] = UTCDateTime(max(st["times"]))
            kept.append(e)
        self.events = kept

        index = {e["label"]: i for i, e in enumerate(self.events)}
        self._pick_event = {}
        for tr in self.trace_list:
            for entry in getattr(tr.stats, "picks", []) or []:
                i = index.get(entry.get("event"))
                if i is not None and entry.get("time") is not None:
                    self._pick_event[(tr.id, round(entry["time"], 3))] = i

    def print_event_summary(self):
        """Print the imported events: time, picks, stations, time span."""
        self._refresh_events()
        if not self.events:
            print("[INFO] No events loaded.")
            return
        total = sum(e.get("n_picks", 0) for e in self.events)
        print(f"[INFO] {len(self.events)} event(s), {total} picks:")
        print(f"   {'#':>3}  {'Event':<14} {'Time (P centroid)':<23} {'Picks':>5} "
              f"{'Shown':>5} {'Stations':>8} {'Span (s)':>9}")
        max_rows = 50
        for i, e in enumerate(self.events, start=1):
            if i > max_rows:
                print(f"   ... {len(self.events) - max_rows} more event(s) not listed.")
                break
            span = e["last"] - e["first"]
            print(f"   {i:>3}  {e['label'][:14]:<14} {e['time'].strftime('%Y-%m-%d %H:%M:%S.%f')[:-4]:<23} "
                  f"{e['n_picks']:>5} {e['matched']:>5} {e['n_stations']:>8} {span:>9.2f}")

    def _pick_color(self, trace_id, pick_time):
        """Colour of the event the pick belongs to, red if it belongs to none."""
        try:
            ts = UTCDateTime(pick_time).timestamp
        except Exception:
            return 'r'
        idx = self._pick_event.get((trace_id, round(ts, 3)))
        if idx is None or idx >= len(self.events):
            return 'r'
        return self.events[idx].get("color", self.EVENT_COLORS[idx % len(self.EVENT_COLORS)])

    def _remove_event_artists(self):
        for artist in self.event_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self.event_artists = []

    def _draw_events(self):
        """
        Draw every imported event inside the displayed time range: a solid vertical
        line on all subplots (event colour) and a label on the top subplot.
        Disabled with plot_config['show_events'] = False.
        """
        self._remove_event_artists()
        if not self.events or not self.plot_config.get("show_events", True):
            return
        if self.axs is None or not getattr(self, "displayed_traces", None):
            return

        t_min = min(tr.stats.starttime for tr in self.displayed_traces)
        t_max = max(tr.stats.endtime for tr in self.displayed_traces)
        ax0 = self.axs[0]

        for i, ev in enumerate(self.events):
            t = ev.get("time")
            if t is None or not (t_min <= t <= t_max):
                continue  # drawing it would stretch the time axis
            color = ev.get("color", self.EVENT_COLORS[i % len(self.EVENT_COLORS)])
            x = mdt.date2num(t.datetime)
            for ax in self.axs:
                line = ax.axvline(x=x, color=color, linestyle='-', linewidth=1.2, alpha=0.8, zorder=4)
                line._surfq_event = ev["label"]
                self.event_artists.append(line)
            # label at the top of the first subplot (x in data units, y in axes fraction)
            label = ax0.text(x, 0.98, f"{ev['label']}\n{t.strftime('%H:%M:%S.%f')[:-4]}",
                             transform=ax0.get_xaxis_transform(), fontsize=7, color="white",
                             ha="center", va="top", zorder=6, clip_on=True,
                             bbox=dict(boxstyle="round,pad=0.2", fc=color, ec=color, alpha=0.85))
            self.event_artists.append(label)

    _SURFQUAKE_PICK_COLUMNS = ['Station_name', 'Instrument', 'Component', 'P_phase_onset', 'P_phase_descriptor', 'First_Motion', 'Date', 'Hour_min', 'Seconds', 'Err', 'ErrMag', 'Coda_duration', 'Amplitude', 'Period']

    @staticmethod
    def _pick_row(columns, station, channel, entry):
        """
        One table row in the given column layout. An imported pick keeps its
        original row (same layout); a new pick is built from its values.
        """
        raw = entry.get("raw")
        if isinstance(raw, dict) and all(c in raw for c in columns):
            return [raw[c] for c in columns]

        phase = (entry.get("phase") or "?").upper()
        pol = (entry.get("polarity") or "?").upper()
        # ISP/NLLoc polarity mapping: S polarity as +/-
        fm = "+" if (phase.startswith("S") and pol == "U") else \
            "-" if (phase.startswith("S") and pol == "D") else \
            (pol if pol in ("U", "D", "?") else "?")
        t = UTCDateTime(entry["time"])
        sec_val = t.second + t.microsecond * 1e-6
        if sec_val >= 60:
            sec_val = 59.999  # guard rare round-up
        err = PlotProj._to_float(entry.get("err"), 0.0)
        isp_layout = "GAU" in columns  # ISP nll_input: 'GAU' column, number in 'Err'
        values = {
            "Station_name": station or "UNK", "Instrument": "?", "Component": channel or "?",
            "P_phase_onset": "?", "P_phase_descriptor": phase, "First_Motion": fm,
            "Date": t.strftime("%Y%m%d"), "Hour_min": t.strftime("%H%M"), "Hourmin": t.strftime("%H%M"),
            "Seconds": f"{sec_val:06.3f}", "GAU": "GAU",
            "Err": f"{err:.2E}" if isp_layout else "GAU", "ErrMag": f"{err:.2E}",
            "Coda_duration": f"{PlotProj._to_float(entry.get('coda'), 0.0):.1f}",
            "Amplitude": f"{PlotProj._to_float(entry.get('amplitude'), 0.0):.2f}",
            "Period": f"{PlotProj._to_float(entry.get('period'), 0.0):.2f}",
        }
        return [values.get(c, "?") for c in columns]

    def write_isp_table_manual(self, filepath: str, delimiter: str = None, write_header_when_empty: bool = True):
        """
        Overwrite the pick table with the current picks.

        When the picks come from an imported file, that file's layout is kept:
        same columns and delimiter, and the same event separators
          - 'blank'       : events separated by a blank line (ISP nll_input)
          - 'event_lines' : blank line + 'Event_X' line (coincidence trigger)
        Each event block is written with its header. Picks added later go to their
        event; picks without event are written in the last block (in a 'blank'
        file that block is read back as a new event, after the existing ones). Picks of stations not loaded
        or of traces no longer shown are written too, so nothing is lost.
        If there are no picks, still overwrite the file:
          - If write_header_when_empty=True (default): write only the header row.
          - If False: create an empty file.
        """
        import os, tempfile

        layout = self._pick_layout or {"columns": self._SURFQUAKE_PICK_COLUMNS, "delim": " ",
                                       "style": "single"}
        columns = layout["columns"]
        delim = delimiter if delimiter is not None else layout["delim"]
        header = delim.join(columns)

        if self.events:
            self._refresh_events()
        # events / picks outside the load time window are written back too
        hidden = getattr(self, "_hidden_events", [])
        all_events = sorted(self.events + hidden, key=lambda e: e["time"])
        labels = [e["label"] for e in all_events]
        free_rows, event_rows = [], {lab: [] for lab in labels}
        hidden_records = [(s, c, e, None, False) for ev in hidden for s, c, e in ev["rows"]]
        hidden_records += [(s, c, e, None, False) for s, c, e in getattr(self, "_hidden_free", [])]
        # same row order as the imported file; new picks after them, by time
        records = sorted(self._all_pick_records() + hidden_records,
                         key=lambda r: (self._pick_order.get(self._pick_key(r[0], r[2]), float("inf")),
                                        r[2]["time"]))
        for station, channel, entry, _, _ in records:
            row = self._pick_row(columns, station, channel, entry)
            lab = entry.get("event")
            (event_rows[lab] if lab in event_rows else free_rows).append(row)

        blocks = []
        for ev in all_events:
            if event_rows[ev["label"]]:
                blocks.append((ev, event_rows[ev["label"]]))
        if free_rows:
            # last block: the events before it keep their number when the file is reloaded
            blocks.append((None, free_rows))

        # Always overwrite (even if there are no rows)
        dirpath = os.path.dirname(os.path.abspath(filepath)) or "."
        with tempfile.NamedTemporaryFile("w", delete=False, dir=dirpath) as tf:
            tmp = tf.name
            if not blocks and write_header_when_empty:
                tf.write(header + "\n")
            for n, (ev, rows) in enumerate(blocks):
                if n:
                    tf.write("\n")  # events are separated by a blank line
                if ev is not None and (layout["style"] == "event_lines" or self._pick_layout is None):
                    line = ev.get("line") or ev["label"]
                    tf.write((line if line.lower().startswith("event") else f"Event {line}") + "\n")
                tf.write(header + "\n")
                for r in rows:
                    tf.write(delim.join(map(str, r)) + "\n")
        os.replace(tmp, filepath)

        n_rows = sum(len(rows) for _, rows in blocks)
        if n_rows:
            n_ev = sum(1 for ev, _ in blocks if ev is not None)
            where = f" in {n_ev} event(s)" if n_ev else ""
            print(f"[INFO] Wrote {n_rows} picks{where} to pick table (overwritten): {filepath}")
        else:
            msg = "[INFO] No picks remain — CSV overwritten "
            msg += "(header only)." if write_header_when_empty else "(empty file)."
            print(msg, filepath)
