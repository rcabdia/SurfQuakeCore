# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: rf_core.py
# Program: surfQuake & ISP
# Purpose: Compute receiver functions from the event file of rf_cut (rf_compute)
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

"""
Stage 2 of the receiver-function workflow.

Reads events.h5 (rf_cut), rotates each record (ZRT or LQT), deconvolves and applies automatic
quality control plus an optional manual reject list. Output:

    rfs.h5
      attrs: format, settings (JSON), phase, rotation, method, components
      /NET.STA                       attrs: stla, stlo, stel (m)
          /EVENT_ID  (ncomp, npts)   receiver functions, rows = components (first one is the main
                                     one: R/Q for P receiver functions)
              attrs: components, delta, tshift (time axis t = -tshift + i*delta), baz,
                     dist_degrees, ray_param (s/deg), incident_angle, mag, evla, evlo, evdp,
                     otime, snr, iterations, fit (%), p_peak_time, p_peak_amp, later_amp_ratio,
                     auto_accepted, manual_rejected, accepted, reject_reason

Sign convention: for P receiver functions the direct P is positive on R and on Q (the Q component of
ObsPy's ZNE->LQT rotation points opposite to R, so it is flipped).
"""

import json
import os

import glob

import h5py
import numpy as np
from obspy import Trace, UTCDateTime
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.filter import bandpass
from obspy.signal.rotate import rotate_ne_rt, rotate_zne_lqt

from surfquakecore.receiver_functions.deconvolution import (hann_taper, iterative_deconvolution,
                                                            rf_time_axis, waterlevel_deconvolution)
from surfquakecore.receiver_functions.rf_utils import (RFS_FORMAT, _decode, is_rejected, match_any,
                                                       read_reject_file, to_attr)

DEFAULT_COMPUTE_CONFIG = {
    "input_file": "/path/to/output/rf_events.h5",
    "output_file": "/path/to/output/rfs.h5",
    "stations": [],
    "rotation": "ZRT",
    "components": None,
    "method": "iterative",
    "gauss": 1.0,
    "w0": 0.0,
    "time_shift": 5.0,
    "water_level": 0.01,
    "max_iterations": 400,
    "min_error_change": 0.001,
    "normalize": "max",
    "taper": 0.05,
    "prefilter": {"freqmin": None, "freqmax": None, "corners": 2},
    "qc": {
        "min_snr": 2.0,
        "check_p_peak": True,
        "p_peak_window": 2.0,
        "max_later_amp": 1.0,
        "min_fit": 50.0
    },
    "reject_file": None,
    "plot": True,
    "plot_dir": None,
    "save_individual": True,
    "save_individual_dir": None,
}

# For each rotation, the name of each axis and the aliases accepted in 'components'
_ALIASES = {"ZRT": {"Z": "Z", "L": "Z", "R": "R", "Q": "R", "T": "T"},
            "LQT": {"L": "L", "Z": "L", "Q": "Q", "R": "Q", "T": "T"}}


def rotate_record(z, n, e, baz, inc, rotation):
    """{'Z','R','T'} or {'L','Q','T'} arrays from Z, N, E."""
    rotation = rotation.upper()
    if rotation == "ZRT":
        r, t = rotate_ne_rt(n, e, baz)
        return {"Z": z, "R": r, "T": t}
    if rotation == "LQT":
        l, q, t = rotate_zne_lqt(z, n, e, baz, inc)
        return {"L": l, "Q": q, "T": t}
    raise ValueError("rotation must be 'ZRT' or 'LQT'")


def _source_component(phase, rotation):
    if phase == "P":
        return "Z" if rotation == "ZRT" else "L"
    return "R" if rotation == "ZRT" else "Q"


def default_components(phase, rotation):
    if phase == "P":
        return ["R", "T"] if rotation == "ZRT" else ["Q", "T"]
    return ["Z"] if rotation == "ZRT" else ["L"]


def compute_receiver_function(record, phase, rotation, components, cfg):
    """
    Receiver functions of one 3-component record.

    Parameters
    ----------
    record : dict
        'z', 'n', 'e' arrays, 'delta', 'baz', 'incident_angle'.
    phase : 'P' or 'S'
    rotation : 'ZRT' or 'LQT'
    components : list of str
        Components to deconvolve (names of the chosen rotation).
    cfg : dict
        Settings (see DEFAULT_COMPUTE_CONFIG).

    Returns
    -------
    rfs : array (ncomp, npts)
    info : dict with 'iterations' and 'fit' of the first component (NaN for water level)
    """
    delta = record["delta"]
    rot = rotate_record(record["z"], record["n"], record["e"], record["baz"],
                        record["incident_angle"], rotation)

    pf = cfg.get("prefilter") or {}
    fmin, fmax = pf.get("freqmin"), pf.get("freqmax")
    taper = cfg.get("taper", 0.05)
    for k in list(rot):
        x = np.asarray(rot[k], dtype=np.float64)
        x = x - np.mean(x)
        if taper:
            x = hann_taper(x, taper)
        if fmin and fmax:
            x = bandpass(x, fmin, fmax, 1.0 / delta, corners=int(pf.get("corners", 2)), zerophase=True)
        rot[k] = x

    src_name = _source_component(phase, rotation)
    source = rot[src_name]
    method = str(cfg.get("method", "iterative")).lower()
    # 'max' scales every component by the maximum of the main one (keeps T/R ratios), so the
    # deconvolution itself is run without normalisation in that case
    norm = str(cfg.get("normalize", "max")).lower() if cfg.get("normalize", "max") is not True else "max"
    deconv_norm = "none" if norm == "max" else norm
    out, info = [], {"iterations": -1, "fit": np.nan}
    for i, comp in enumerate(components):
        response = rot[comp]
        if method in ("iterative", "time-domain", "time_domain"):
            rf, it, fit = iterative_deconvolution(
                response, source, delta, gauss=cfg["gauss"], tshift=cfg["time_shift"],
                max_iterations=int(cfg["max_iterations"]), min_error_change=cfg["min_error_change"],
                w0=cfg.get("w0", 0.0), normalize=deconv_norm)
            if i == 0:
                info = {"iterations": it, "fit": fit}
        elif method in ("waterlevel", "water_level", "water-level"):
            rf = waterlevel_deconvolution(
                response, source, delta, gauss=cfg["gauss"], water_level=cfg["water_level"],
                tshift=cfg["time_shift"], w0=cfg.get("w0", 0.0), normalize=deconv_norm)
        else:
            raise ValueError(f"Unknown method '{cfg.get('method')}' (use 'iterative' or 'waterlevel')")
        # ObsPy's Q points opposite to R: flip when exactly one of response/source is Q
        if (comp == "Q") != (src_name == "Q"):
            rf = -rf
        out.append(rf)
    out = np.array(out)
    if norm == "max":
        peak = np.max(np.abs(out[0]))
        if peak > 0:
            out /= peak
    return out, info


def quality_control(rf, time, info, snr, phase, qc, rotation="ZRT"):
    """
    Automatic quality control of the main receiver function.

    The direct-P checks (positive peak near t=0, later arrivals not larger than it) only apply to
    ZRT P receiver functions: in LQT the direct P is removed from Q by the rotation.

    Returns
    -------
    accepted : bool
    reasons : list of str
    metrics : dict (p_peak_time, p_peak_amp, later_amp_ratio)
    """
    qc = qc or {}
    reasons = []
    metrics = {"p_peak_time": np.nan, "p_peak_amp": np.nan, "later_amp_ratio": np.nan}

    if not np.all(np.isfinite(rf)) or np.max(np.abs(rf)) == 0:
        return False, ["not finite or zero"], metrics

    min_snr = qc.get("min_snr")
    if min_snr is not None and snr is not None and np.isfinite(snr) and snr < min_snr:
        reasons.append(f"snr {snr:.1f} < {min_snr}")

    min_fit = qc.get("min_fit")
    if min_fit is not None and np.isfinite(info.get("fit", np.nan)) and info["fit"] < min_fit:
        reasons.append(f"fit {info['fit']:.0f}% < {min_fit}%")

    if phase == "P" and str(rotation).upper() == "ZRT":
        win = float(qc.get("p_peak_window", 2.0))
        near = np.abs(time) <= win
        if np.any(near):
            idx = np.where(near)[0]
            i_peak = idx[np.argmax(np.abs(rf[idx]))]
            p_amp = rf[i_peak]
            metrics["p_peak_time"] = float(time[i_peak])
            metrics["p_peak_amp"] = float(p_amp)
            if qc.get("check_p_peak", True) and p_amp <= 0:
                reasons.append("direct P peak is negative")
            later = time > win
            if np.any(later) and p_amp != 0:
                ratio = float(np.max(np.abs(rf[later])) / abs(p_amp))
                metrics["later_amp_ratio"] = ratio
                max_later = qc.get("max_later_amp")
                if max_later is not None and ratio > max_later:
                    reasons.append(f"later arrivals {ratio:.2f} x direct P")
        elif qc.get("check_p_peak", True):
            reasons.append("time window does not contain t=0")

    return len(reasons) == 0, reasons, metrics


def write_individual_rfs(folder, sta_key, sta_attrs, event_id, event_attrs, rfs, components, delta, tshift):
    """
    Write one H5 file per component of an accepted receiver function, readable by quick / processing.

    File: <folder>/NET.STA/NET.STA.LOC.CHA.EVENT_ID.h5, with CHA = band code + component (e.g. HHR).
    starttime = P arrival - tshift, so the direct P is tshift seconds after the first sample.
    Header: stats.geodetic as written by processing (analysis_events._set_header):
        {'otime': origin timestamp, 'geodetic': [dist_km, az, baz, incidence],
         'event': [evla, evlo, evdp], 'arrivals': [{'phase', 'time', 'ray_param', 'incident_angle'}]}
    """
    key_net, _, key_sta = sta_key.partition(".")
    net = str(sta_attrs.get("network", "") or key_net)
    sta = str(sta_attrs.get("station", "") or key_sta)
    # band code and location from the channels used by rf_cut (e.g. '9H.TR03..HHZ')
    loc, band = "", "HH"
    channels = event_attrs.get("channels") or []
    if isinstance(channels, str):
        try:
            channels = json.loads(channels)
        except ValueError:
            channels = [channels]
    if channels:
        parts = str(channels[0]).split(".")
        if len(parts) == 4:
            loc, band = parts[2], parts[3][:2]

    otime = UTCDateTime(event_attrs["otime"])
    p_time = otime + float(event_attrs["atime"])
    evla, evlo = float(event_attrs["evla"]), float(event_attrs["evlo"])
    evdp = float(event_attrs.get("evdp", 0.0))
    dist_m, az, baz = gps2dist_azimuth(evla, evlo, float(sta_attrs["stla"]), float(sta_attrs["stlo"]))
    inc = float(event_attrs.get("incident_angle", np.nan))
    arrival = {"phase": str(event_attrs.get("phase", "P")), "time": p_time.timestamp,
               "ray_param": float(event_attrs.get("ray_param", np.nan)), "incident_angle": inc}

    out_dir = os.path.join(folder, sta_key)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for row, comp in enumerate(components):
        tr = Trace(data=np.asarray(rfs[row], dtype=np.float32))
        tr.stats.network, tr.stats.station, tr.stats.location = net, sta, loc
        tr.stats.channel = f"{band}{comp}"
        tr.stats.delta = delta
        tr.stats.starttime = p_time - tshift
        tr.stats["geodetic"] = {
            "otime": otime.timestamp,
            "geodetic": [dist_m / 1000.0, az, baz, inc],
            "event": [evla, evlo, evdp],
            "arrivals": [arrival]}
        path = os.path.join(out_dir, f"{tr.id}.{event_id}.h5")
        tr.write(path, format="H5")
        paths.append(path)
    return paths


class RFComputer:

    def __init__(self, cfg):
        self.cfg = {**DEFAULT_COMPUTE_CONFIG, **cfg}
        self.cfg["qc"] = {**DEFAULT_COMPUTE_CONFIG["qc"], **(cfg.get("qc") or {})}

    def run(self):
        cfg = self.cfg
        input_file = os.path.abspath(os.path.expanduser(cfg["input_file"]))
        output_file = os.path.abspath(os.path.expanduser(cfg["output_file"]))
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        rotation = str(cfg["rotation"]).upper()
        if rotation not in _ALIASES:
            raise ValueError("rotation must be 'ZRT' or 'LQT'")
        rules = read_reject_file(cfg.get("reject_file"))
        indiv_dir = None
        if cfg.get("save_individual", True):
            indiv_dir = os.path.abspath(os.path.expanduser(
                cfg.get("save_individual_dir") or os.path.join(os.path.dirname(output_file), "rfs_individual")))
        n_files = 0

        n_total = n_acc = 0
        with h5py.File(input_file, "r") as fin, h5py.File(output_file, "w") as fout:
            phases = set()
            for sta in fin:
                for ev in fin[sta]:
                    phases.add(_decode(fin[sta][ev].attrs["phase"]))
            if len(phases) > 1:
                raise ValueError(f"{input_file} mixes phases {phases}; cut them in separate files")
            phase = phases.pop() if phases else "P"

            comps_cfg = cfg.get("components") or default_components(phase, rotation)
            components = []
            for c in comps_cfg:
                name = _ALIASES[rotation].get(str(c).upper())
                if name is None:
                    raise ValueError(f"Unknown component '{c}' for rotation {rotation}")
                if name not in components:
                    components.append(name)

            fout.attrs["format"] = RFS_FORMAT
            fout.attrs["settings"] = json.dumps(cfg, default=str)
            fout.attrs["phase"] = phase
            fout.attrs["rotation"] = rotation
            fout.attrs["method"] = str(cfg["method"])
            fout.attrs["components"] = components
            if phase == "S":
                print("[WARN] S receiver functions are experimental: no time reversal is applied.")

            print(f"[INFO] Phase {phase}, rotation {rotation}, components {components}, "
                  f"method {cfg['method']}, gauss {cfg['gauss']} Hz")
            for sta in sorted(fin.keys()):
                if not match_any(sta, cfg.get("stations")):
                    continue
                gin = fin[sta]
                gout = fout.create_group(sta)
                for k in ("stla", "stlo", "stel", "network", "station"):
                    if k in gin.attrs:
                        gout.attrs[k] = gin.attrs[k]
                n_sta = n_sta_acc = 0
                sta_attrs = {k: _decode(v) for k, v in gin.attrs.items()}
                if indiv_dir:
                    # files of a previous run are removed, so the folder matches the accepted RFs of this run
                    for old in glob.glob(os.path.join(indiv_dir, sta, f"{sta}.*.h5")):
                        os.remove(old)
                for ev in sorted(gin.keys()):
                    d = gin[ev]
                    a = {k: _decode(v) for k, v in d.attrs.items()}
                    data = d[()].astype(np.float64)
                    order = list(a.get("components", ["Z", "N", "E"]))
                    record = {"z": data[order.index("Z")], "n": data[order.index("N")],
                              "e": data[order.index("E")], "delta": float(a["delta"]),
                              "baz": float(a["baz"]), "incident_angle": float(a["incident_angle"])}
                    try:
                        rfs, info = compute_receiver_function(record, phase, rotation, components, cfg)
                    except Exception as e:
                        print(f"[WARN] {sta} {ev}: deconvolution failed ({e})")
                        continue
                    time = rf_time_axis(rfs.shape[1], record["delta"], cfg["time_shift"])
                    snr = float(a.get("snr", np.nan))
                    auto_ok, reasons, metrics = quality_control(rfs[0], time, info, snr, phase, cfg["qc"], rotation)
                    manual = is_rejected(sta, ev, rules)
                    if manual:
                        reasons.append("reject list")
                    accepted = auto_ok and not manual

                    dout = gout.create_dataset(ev, data=rfs.astype(np.float32))
                    attrs = {"components": components, "delta": record["delta"],
                             "tshift": float(cfg["time_shift"]), "phase": phase,
                             "iterations": int(info["iterations"]), "fit": float(info["fit"]),
                             "auto_accepted": bool(auto_ok), "manual_rejected": bool(manual),
                             "accepted": bool(accepted), "reject_reason": "; ".join(reasons), **metrics}
                    for k in ("baz", "az", "dist_degrees", "ray_param", "incident_angle", "mag",
                              "mag_type", "evla", "evlo", "evdp", "otime", "snr", "resource_id"):
                        if k in a:
                            attrs[k] = a[k]
                    for k, v in attrs.items():
                        dout.attrs[k] = to_attr(v)
                    if accepted and indiv_dir:
                        try:
                            n_files += len(write_individual_rfs(indiv_dir, sta, sta_attrs, ev, a, rfs, components,
                                                                record["delta"], float(cfg["time_shift"])))
                        except Exception as e:
                            print(f"[WARN] {sta} {ev}: individual RF files not written ({e})")
                    n_sta += 1
                    n_sta_acc += int(accepted)
                print(f"   {sta}: {n_sta} receiver functions, {n_sta_acc} accepted")
                n_total += n_sta
                n_acc += n_sta_acc

        print(f"\n[INFO] {n_total} receiver functions ({n_acc} accepted) written to {output_file}")
        if indiv_dir:
            print(f"[INFO] {n_files} individual RF files (accepted, one per component) written to {indiv_dir}")
        if cfg.get("plot", True) and n_total:
            from surfquakecore.receiver_functions.rf_plot import plot_station_sections
            plot_dir = cfg.get("plot_dir") or os.path.join(os.path.dirname(output_file), "rf_figures")
            plot_station_sections(output_file, plot_dir, stations=cfg.get("stations"))
        return output_file
