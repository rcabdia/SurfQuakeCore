#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
record_section.py

Record section of the waveforms prepared for the moment tensor inversion (one panel per component,
traces sorted and placed by epicentral distance, time axis in dates), drawn in the style of the record
section of :mod:`surfquakecore.seismoplot.plot`.

The time window runs from 30 s before the origin to the expected end of the Rayleigh wave train at the
farthest station, plus an extension that grows with distance (dispersion spreads the Rayleigh waves over
more cycles further away):

    t_end = origin + d_max / U_R + max(30 s, 0.25 * d_max / U_R),   U_R = 3.0 km/s
"""

import numpy as np
import matplotlib
import matplotlib.dates as mdt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from obspy import UTCDateTime
from obspy.geodetics.base import gps2dist_azimuth

PRE_ORIGIN = 30.0  # s before the origin
RAYLEIGH_VELOCITY = 3.0  # km/s, slow end of the Rayleigh wave train
MIN_EXTENSION = 30.0  # s
EXTENSION_FRACTION = 0.25  # of the Rayleigh travel time to the farthest station

# component panels; after MTIManager.rotate_to_ne the channels 1/2 hold N/E data under their original names
_PANELS = (('Z', ('Z',)), ('N', ('N', '1')), ('E', ('E', '2')))


def record_section_window(origin_time, max_distance_km):
    """Start and end (UTCDateTime) of the record section for an event and its farthest station."""
    origin_time = UTCDateTime(origin_time)
    rayleigh = max(max_distance_km, 0.0) / RAYLEIGH_VELOCITY
    extension = max(MIN_EXTENSION, EXTENSION_FRACTION * rayleigh)
    return origin_time - PRE_ORIGIN, origin_time + rayleigh + extension


def trace_height(distances_km, max_distance_km):
    """
    Half-height of every trace (km on the distance axis): 60 % of the mean spacing between stations,
    kept between 1.5 % and 8 % of the maximum distance so that the section reads the same at 50 km or 500 km.
    """
    d = np.sort(np.asarray(distances_km, float))
    span = max(max_distance_km, 1.0)
    spacing = (d[-1] - d[0]) / (len(d) - 1) if len(d) > 1 else 0.1 * span
    return float(np.clip(0.6 * spacing, 0.015 * span, 0.08 * span))


def _distances(stream, inventory, origin_time, lat, lon):
    """Epicentral distance (km) of every trace, from the inventory; NaN where it cannot be computed."""
    out = []
    for tr in stream:
        try:
            coords = inventory.get_coordinates(tr.id, UTCDateTime(origin_time))
            d, _, _ = gps2dist_azimuth(lat, lon, coords['latitude'], coords['longitude'])
            out.append(d / 1e3)
        except Exception:
            out.append(np.nan)
    return np.array(out)


def plot_record_section(stream, inventory, origin_time, outfile, lat=None, lon=None, dpi=150):
    """
    Save the record section of ``stream`` to ``outfile``.

    :param stream: processed waveforms (velocity), any components Z / N / E / 1 / 2
    :param inventory: ObsPy inventory with the station coordinates
    :param origin_time: origin time of the event
    :param outfile: path of the image
    :param lat: event latitude; with ``lon`` places the traces by epicentral distance. Without them (or when
        a station is missing from the inventory) the traces are drawn one row per station, by station name.
    :param lon: event longitude
    :return: ``outfile``, or ``None`` if there was nothing to plot
    """
    if len(stream) == 0:
        return None
    origin_time = UTCDateTime(origin_time)

    by_distance = lat is not None and lon is not None
    dist = _distances(stream, inventory, origin_time, float(lat), float(lon)) if by_distance else None
    if dist is None or not np.all(np.isfinite(dist)):
        by_distance = False
        # one row per station, alphabetically
        names = sorted({f"{tr.stats.network}.{tr.stats.station}" for tr in stream})
        dist = np.array([names.index(f"{tr.stats.network}.{tr.stats.station}") + 1.0 for tr in stream])
        max_dist = 0.0
        height = 0.4
    else:
        max_dist = float(np.max(dist))
        height = trace_height(np.unique(np.round(dist, 3)), max_dist)

    start, end = record_section_window(origin_time, max_dist)

    fig = Figure(figsize=(15, 8 if len(stream) < 30 else 11))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(_PANELS), sharey=True)
    lw = matplotlib.rcParams.get('lines.linewidth', 0.6)
    lw = min(lw, 0.8)

    labels = {}  # station -> distance, written once on the right of the last panel
    for ax, (title, codes) in zip(axes, _PANELS):
        rows = [(d, tr) for d, tr in zip(dist, stream) if tr.stats.channel[-1:] in codes]
        rows.sort(key=lambda item: item[0])
        for d, tr in rows:
            piece = tr.slice(start, end)
            if piece.stats.npts < 2:
                continue
            data = piece.data.astype(float)
            peak = np.max(np.abs(data))
            norm = data / peak if peak > 0 else data
            ax.plot(piece.times('matplotlib'), norm * height + d, color='black', linewidth=lw, alpha=0.85)
            labels[piece.stats.station] = d
        ax.axvline(mdt.date2num(origin_time.datetime), color='red', linestyle='--', linewidth=1.0, alpha=0.8)
        ax.set_title(title, fontsize=12)
        ax.set_xlim(mdt.date2num(start.datetime), mdt.date2num(end.datetime))
        locator = mdt.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdt.DateFormatter('%H:%M:%S'))
        ax.grid(True, linestyle=':', linewidth=0.4, alpha=0.6)
        if not rows:
            ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', va='center', color='0.5')

    for station, d in labels.items():
        axes[-1].annotate(station, xy=(1.0, d), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                          textcoords='offset points', va='center', ha='left', fontsize=8, annotation_clip=False)
    if by_distance:
        axes[0].set_ylabel('Epicentral distance [km]')
        axes[0].set_ylim(max(0.0, float(np.min(dist)) - 2 * height), max_dist + 2 * height)
    else:
        axes[0].set_ylabel('Station')
        axes[0].set_yticks([])
        axes[0].set_ylim(0, float(np.max(dist)) + 1)
    fig.supxlabel(f"Time (UTC) {origin_time.strftime('%Y-%m-%d')}  —  red line: origin time "
                  f"{origin_time.strftime('%H:%M:%S')}", fontsize=10)
    fig.suptitle('Record section of the processed waveforms (velocity, each trace normalised)', fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.95, bottom=0.10, top=0.90, wspace=0.12)
    fig.savefig(outfile, dpi=dpi)
    return outfile
