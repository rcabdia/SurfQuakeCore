# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: cut.py
# Program: surfQuake & ISP
# Purpose: Cut teleseismic event windows for receiver-function analysis (rf_cut)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

"""
Stage 1 of the receiver-function workflow.

For every event of a catalog and every station of the inventory with data in a SurfProject, the
three-component record around the P (or S) arrival is cut, cleaned (response removal, rotation to
Z/N/E, optional resampling), checked (gaps, completeness, SNR) and written to an HDF5 file:

    events.h5
      attrs: format, settings (JSON)
      /NET.STA                      attrs: stla, stlo, stel (m), network, station
          /EVENT_ID  (3, npts)      rows Z, N, E; first sample at (arrival - time_before)
              attrs: components, delta, time_before, otime, atime (s after origin), phase,
                     dist_degrees, baz, az, incident_angle, ray_param (s/deg), evla, evlo,
                     evdp (km), mag, mag_type, snr, resource_id, channels

EVENT_ID is the origin time (YYYYmmddTHHMMSS). Running again on the same file replaces the
records that are cut again and keeps the others.
"""

import json
import os
import re

import h5py
import numpy as np
from obspy import read, read_events, read_inventory, Stream, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, locations2degrees

from surfquakecore.receiver_functions.rf_utils import (EVENTS_FORMAT, load_taup_model, make_event_id,
                                                       match_any, station_key, to_attr)

DEFAULT_CUT_CONFIG = {
    "data": "/path/to/surfquake_project.pkl  (or a folder with waveform files)",
    "inventory_file": "/path/to/inventory.xml",
    "catalog_file": "/path/to/catalog.xml",
    "fdsn": {"client": None, "starttime": "2020-01-01T00:00:00", "endtime": "2021-01-01T00:00:00",
             "min_magnitude": 5.5},
    "output_file": "/path/to/output/rf_events.h5",
    "networks": "*",
    "stations": "*",
    "channel_priority": ["HH", "BH", "EH", "SH", "HN"],
    "phase": "P",
    "earth_model": "iasp91",
    "min_distance": 30.0,
    "max_distance": 90.0,
    "min_magnitude": 5.5,
    "max_magnitude": 10.0,
    "min_depth": 0.0,
    "max_depth": 800.0,
    "time_before": 30.0,
    "time_after": 90.0,
    "noise_window": 60.0,
    "noise_gap_before_phase": 10.0,
    "snr_signal_window": 20.0,
    "snr_freqmin": 0.05,
    "snr_freqmax": 2.0,
    "min_snr": 2.0,
    "remove_response": True,
    "units": "VEL",
    "pre_filt": None,
    "water_level": 60.0,
    "sampling_rate": None,
}


# ------------------------------------------------------------------ #
# Inputs                                                               #
# ------------------------------------------------------------------ #

def load_project(data):
    """SurfProject from a saved project pickle or from a folder of waveform files."""
    from surfquakecore.project.surf_project import SurfProject
    data = os.path.abspath(os.path.expanduser(data))
    if os.path.isfile(data):
        project = SurfProject.load_project(data)
    elif os.path.isdir(data):
        project = SurfProject(data)
        project.search_files(verbose=False)
    else:
        raise FileNotFoundError(f"Data not found: {data}")
    if not project.project:
        raise ValueError(f"The project built from {data} has no waveform files")
    return project


def load_catalog(cfg):
    """Catalog from catalog_file (QuakeML, e.g. from buildcatalog) or from an FDSN query."""
    path = cfg.get("catalog_file")
    if path and os.path.isfile(os.path.expanduser(path)):
        return read_events(os.path.expanduser(path))
    fdsn = cfg.get("fdsn") or {}
    if fdsn.get("client"):
        from obspy.clients.fdsn import Client
        client = Client(fdsn["client"])
        kwargs = {"starttime": UTCDateTime(fdsn["starttime"]), "endtime": UTCDateTime(fdsn["endtime"]),
                  "minmagnitude": fdsn.get("min_magnitude", cfg.get("min_magnitude", 5.5))}
        print(f"[INFO] Requesting catalog from FDSN {fdsn['client']} ...")
        catalog = client.get_events(**kwargs)
        out = os.path.splitext(cfg["output_file"])[0] + "_catalog.xml"
        catalog.write(out, format="QUAKEML")
        print(f"[INFO] Catalog with {len(catalog)} events saved to {out}")
        return catalog
    raise ValueError("Give an existing 'catalog_file' (QuakeML) or an 'fdsn' section with a client")


def inventory_stations(inventory, networks="*", stations="*"):
    """{'NET.STA': (net, sta, lat, lon, elev_m)} from the inventory."""
    out = {}
    for net in inventory:
        if not match_any(net.code, networks):
            continue
        for sta in net:
            if not match_any(sta.code, stations):
                continue
            out.setdefault(station_key(net.code, sta.code),
                           (net.code, sta.code, sta.latitude, sta.longitude, sta.elevation))
    return out


def event_parameters(event):
    """(origin, magnitude, mag_type) using the preferred origin/magnitude, or the first ones."""
    origin = event.preferred_origin() or (event.origins[0] if event.origins else None)
    magnitude = event.preferred_magnitude() or (event.magnitudes[0] if event.magnitudes else None)
    if magnitude is None:
        return origin, None, None
    return origin, magnitude.mag, magnitude.magnitude_type


# ------------------------------------------------------------------ #
# Waveforms                                                            #
# ------------------------------------------------------------------ #

def _choose_band(stream, priority):
    """First band+instrument code of ``priority`` with Z and two horizontals, else any complete one."""
    bands = {}
    for tr in stream:
        bands.setdefault(tr.stats.channel[:2], set()).add(tr.stats.channel[-1].upper())

    def complete(comps):
        return "Z" in comps and len(comps - {"Z"}) >= 2

    for band in list(priority or []) + sorted(bands):
        if band in bands and complete(bands[band]):
            return band
    return None


def _read_window(project, net, sta, t1, t2, priority):
    files = project.get_files_in_window(t1, t2, margin=1.0, net=re.escape(net), station=re.escape(sta))
    if not files:
        return None, "no data files"
    st = Stream()
    for f in files:
        try:
            st += read(f, starttime=t1, endtime=t2)
        except Exception as e:
            print(f"[WARN] Could not read {f}: {e}")
    st = st.select(network=net, station=sta)
    if len(st) == 0:
        return None, "no data in window"
    band = _choose_band(st, priority)
    if band is None:
        return None, "no complete 3-component band"
    st = Stream([tr for tr in st if tr.stats.channel[:2] == band])
    # A single location code: the first one in sorted order that has all components
    locs = sorted({tr.stats.location for tr in st})
    for loc in locs:
        sel = Stream([tr for tr in st if tr.stats.location == loc])
        if _choose_band(sel, [band]) is not None:
            st = sel
            break
    return st, None


def _prepare(st, inventory, t1, t2, cfg):
    """Merge, check gaps, remove response, rotate to ZNE, resample. Returns (stream, error)."""
    st.merge(method=1)
    for tr in st:
        if np.ma.is_masked(tr.data):
            return None, f"gaps in {tr.id}"
        if tr.stats.starttime > t1 + tr.stats.delta or tr.stats.endtime < t2 - tr.stats.delta:
            return None, f"incomplete data in {tr.id}"
    st.detrend("demean")
    st.detrend("linear")
    st.taper(max_percentage=0.05, type="hann")

    if cfg.get("remove_response", True):
        try:
            for tr in st:
                pre_filt = cfg.get("pre_filt")
                if not pre_filt:
                    nyq = 0.5 * tr.stats.sampling_rate
                    pre_filt = [0.005, 0.01, 0.8 * nyq, 0.9 * nyq]
                tr.remove_response(inventory=inventory, pre_filt=pre_filt, output=cfg.get("units", "VEL"),
                                   water_level=cfg.get("water_level", 60.0))
        except Exception as e:
            return None, f"response removal failed ({e})"

    comps = sorted(tr.stats.channel[-1].upper() for tr in st)
    if comps != ["E", "N", "Z"]:
        from surfquakecore.data_processing.seismicUtils import SeismicUtils
        st, n_rot, _ = SeismicUtils.rotate_to_zne_with_inventory(st, inventory, verbose=False)
        comps = sorted(tr.stats.channel[-1].upper() for tr in st)
        if comps != ["E", "N", "Z"] or n_rot == 0:
            return None, f"could not rotate {comps} to ZNE"

    new_sr = cfg.get("sampling_rate")
    if new_sr:
        for tr in st:
            if not np.isclose(tr.stats.sampling_rate, new_sr):
                if tr.stats.sampling_rate > new_sr:
                    tr.filter("lowpass", freq=0.4 * new_sr, corners=8, zerophase=True)
                tr.resample(new_sr)
    if len({round(tr.stats.sampling_rate, 6) for tr in st}) != 1:
        return None, "components with different sampling rates"
    return st, None


def _window(st, t1, npts):
    """Z, N, E arrays of npts samples starting at t1 (nearest sample), or None."""
    out = []
    for comp in "ZNE":
        tr = st.select(component=comp)[0]
        i0 = int(round((t1 - tr.stats.starttime) * tr.stats.sampling_rate))
        if i0 < 0 or i0 + npts > tr.stats.npts:
            return None
        out.append(np.asarray(tr.data[i0:i0 + npts], dtype=np.float64))
    return np.array(out)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

class RFCutter:

    def __init__(self, cfg):
        self.cfg = {**DEFAULT_CUT_CONFIG, **cfg}
        phase = str(self.cfg["phase"]).upper()
        if phase not in ("P", "S"):
            raise ValueError("phase must be 'P' or 'S'")
        self.phase = phase

    def run(self):
        cfg = self.cfg
        output_file = os.path.abspath(os.path.expanduser(cfg["output_file"]))
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

        print("[INFO] Loading data project ...")
        project = load_project(cfg["data"])
        inventory = read_inventory(os.path.expanduser(cfg["inventory_file"]))
        catalog = load_catalog(cfg)
        stations = inventory_stations(inventory, cfg.get("networks"), cfg.get("stations"))
        model = load_taup_model(cfg.get("earth_model", "iasp91"))
        print(f"[INFO] {len(catalog)} events, {len(stations)} stations in the inventory")

        phase_list = ["P", "p", "Pdiff"] if self.phase == "P" else ["S", "s", "Sdiff"]
        tb, ta = float(cfg["time_before"]), float(cfg["time_after"])
        noise_len, noise_gap = float(cfg["noise_window"]), float(cfg["noise_gap_before_phase"])
        pre = max(noise_len + noise_gap, tb) + 20.0  # extra seconds read before the arrival
        post = ta + 20.0

        stats = {"written": 0, "skipped": 0}
        used_ids = set()
        with h5py.File(output_file, "a") as h5:
            h5.attrs["format"] = EVENTS_FORMAT
            h5.attrs["settings"] = json.dumps(cfg, default=str)

            for ievent, event in enumerate(catalog):
                origin, mag, mag_type = event_parameters(event)
                if origin is None or origin.latitude is None:
                    print(f"[WARN] Event {ievent}: no origin, skipped")
                    continue
                if mag is None:
                    print(f"[WARN] Event {origin.time}: no magnitude, skipped")
                    continue
                evdp = (origin.depth or 0.0) / 1000.0  # QuakeML depth is in metres
                if not (cfg["min_magnitude"] <= mag <= cfg["max_magnitude"]):
                    continue
                if not (cfg["min_depth"] <= evdp <= cfg["max_depth"]):
                    continue
                event_id = make_event_id(origin.time, used_ids)
                otime = origin.time
                print(f"[INFO] Event {event_id}  M{mag:.1f}  {origin.latitude:.2f} {origin.longitude:.2f} "
                      f"{evdp:.0f} km")

                for key, (net, sta, stla, stlo, stel) in stations.items():
                    dist = locations2degrees(origin.latitude, origin.longitude, stla, stlo)
                    if not (cfg["min_distance"] <= dist <= cfg["max_distance"]):
                        continue
                    _, az, baz = gps2dist_azimuth(origin.latitude, origin.longitude, stla, stlo)
                    arrivals = model.get_travel_times(source_depth_in_km=evdp, distance_in_degree=dist,
                                                      phase_list=phase_list, receiver_depth_in_km=0.0)
                    if not arrivals:
                        print(f"   {key}: no {self.phase} arrival from TauP, skipped")
                        stats["skipped"] += 1
                        continue
                    arr = arrivals[0]
                    t_arr = otime + arr.time

                    st, err = _read_window(project, net, sta, t_arr - pre, t_arr + post,
                                           cfg.get("channel_priority"))
                    if st is None:
                        if err not in ("no data files", "no data in window"):
                            print(f"   {key}: {err}, skipped")
                        stats["skipped"] += 1
                        continue
                    channels = sorted({tr.id for tr in st})
                    st, err = _prepare(st, inventory, t_arr - pre, t_arr + post, cfg)
                    if st is None:
                        print(f"   {key}: {err}, skipped")
                        stats["skipped"] += 1
                        continue

                    delta = st[0].stats.delta
                    npts = int(round((tb + ta) / delta))
                    signal = _window(st, t_arr - tb, npts)
                    noise_start = t_arr - noise_gap - noise_len
                    if signal is None:
                        print(f"   {key}: incomplete signal window, skipped")
                        stats["skipped"] += 1
                        continue
                    if np.any(np.all(signal == 0, axis=1)):
                        print(f"   {key}: a component has only zeros, skipped")
                        stats["skipped"] += 1
                        continue

                    snr = self._snr(st, t_arr, noise_start, delta)
                    if snr is not None and snr < cfg["min_snr"]:
                        print(f"   {key}: SNR {snr:.1f} < {cfg['min_snr']}, skipped")
                        stats["skipped"] += 1
                        continue

                    g = h5.require_group(key)
                    g.attrs["stla"], g.attrs["stlo"], g.attrs["stel"] = stla, stlo, stel
                    g.attrs["network"], g.attrs["station"] = net, sta
                    if event_id in g:
                        del g[event_id]
                    d = g.create_dataset(event_id, data=signal.astype(np.float32))
                    attrs = {
                        "components": ["Z", "N", "E"], "delta": delta, "time_before": tb,
                        "otime": str(otime), "atime": float(arr.time), "phase": self.phase,
                        "dist_degrees": float(dist), "baz": float(baz), "az": float(az),
                        "incident_angle": float(arr.incident_angle),
                        "ray_param": float(arr.ray_param_sec_degree),
                        "evla": float(origin.latitude), "evlo": float(origin.longitude),
                        "evdp": float(evdp), "mag": float(mag), "mag_type": str(mag_type or ""),
                        "snr": float(snr) if snr is not None else np.nan,
                        "resource_id": str(event.resource_id), "channels": channels}
                    for k, v in attrs.items():
                        d.attrs[k] = to_attr(v)
                    stats["written"] += 1
                    print(f"   {key}: OK  dist={dist:.1f}  baz={baz:.0f}  SNR={snr if snr is not None else float('nan'):.1f}")

        print(f"\n[INFO] {stats['written']} records written to {output_file} "
              f"({stats['skipped']} station-event pairs skipped)")
        return output_file

    def _snr(self, st, t_arr, noise_start, delta):
        """RMS ratio on Z: [arrival, arrival + snr_signal_window] vs the noise window."""
        cfg = self.cfg
        z = st.select(component="Z")[0].copy()
        fmin, fmax = cfg.get("snr_freqmin"), cfg.get("snr_freqmax")
        if fmin and fmax and fmax < 0.5 / delta:
            z.filter("bandpass", freqmin=fmin, freqmax=fmax, corners=4, zerophase=True)
        n_sig = int(round(cfg["snr_signal_window"] / delta))
        n_noise = int(round(cfg["noise_window"] / delta))
        if n_noise <= 0:
            return None
        i_sig = int(round((t_arr - z.stats.starttime) / delta))
        i_noise = int(round((noise_start - z.stats.starttime) / delta))
        if i_noise < 0:
            return None
        sig = z.data[i_sig:i_sig + n_sig]
        noise = z.data[i_noise:i_noise + n_noise]
        rms_noise = _rms(noise)
        return _rms(sig) / rms_noise if rms_noise > 0 else np.inf
