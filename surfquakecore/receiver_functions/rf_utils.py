# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: rf_utils.py
# Program: surfQuake & ISP
# Purpose: Shared helpers of the receiver-function module: earth models, HDF5 I/O, reject lists
#
# Ported from Rfun (ISP), Copyright (C) 2020-2025 Andres Olivar-Castano, GPL-3.0.
# --------------------------------------------------------------------

import fnmatch
import json
import os

import h5py
import numpy as np

RF_ROOT = os.path.dirname(os.path.abspath(__file__))
EARTH_MODELS_DIR = os.path.join(RF_ROOT, "earth_models")
KM_PER_DEG = 111.19

# Data layout version written in the root attributes of events.h5 / rfs.h5
EVENTS_FORMAT = "surfquake_rf_events_v1"
RFS_FORMAT = "surfquake_rf_v1"


# ------------------------------------------------------------------ #
# Earth models                                                         #
# ------------------------------------------------------------------ #

def resolve_model_path(model):
    """
    Return the path of a custom model file, or None if ``model`` is a TauP built-in name.

    ``model`` can be a TauP built-in name ('iasp91', 'ak135', 'prem', ...), the name of a model
    shipped in receiver_functions/earth_models (e.g. 'crust1_ak135') or a path to a .tvel/.nd file.
    """
    if model is None:
        return None
    if os.path.isfile(os.path.expanduser(model)):
        return os.path.abspath(os.path.expanduser(model))
    for ext in (".tvel", ".nd"):
        candidate = os.path.join(EARTH_MODELS_DIR, model + ext)
        if os.path.isfile(candidate):
            return candidate
    return None


def load_taup_model(model="iasp91", build_dir=None):
    """
    TauPyModel for a built-in name, a shipped model name or a .tvel/.nd file.

    Custom models are built once into ``build_dir`` (default: a .taup_models folder next to the
    model file, or ~/.surfquake/taup_models if that folder is not writable) and reused afterwards.
    """
    from obspy.taup import TauPyModel
    from obspy.taup.taup_create import build_taup_model

    path = resolve_model_path(model)
    if path is None:
        return TauPyModel(model=model)

    name = os.path.splitext(os.path.basename(path))[0]
    candidates = [build_dir] if build_dir else [
        os.path.join(os.path.dirname(path), ".taup_models"),
        os.path.join(os.path.expanduser("~"), ".surfquake", "taup_models")]
    last_error = None
    for folder in candidates:
        try:
            os.makedirs(folder, exist_ok=True)
            npz = os.path.join(folder, name + ".npz")
            if not os.path.isfile(npz) or os.path.getmtime(npz) < os.path.getmtime(path):
                build_taup_model(path, output_folder=folder)
            return TauPyModel(model=npz)
        except (OSError, PermissionError) as e:
            last_error = e
    raise RuntimeError(f"Could not build the TauP model {path}: {last_error}")


def velocity_profile(model="iasp91", max_depth=None, build_dir=None):
    """
    Depth, Vp and Vs of a 1D model, ready for np.interp.

    Every layer contributes its top and bottom, so discontinuities appear as two samples at the
    same depth and gradients are interpolated linearly.

    Returns
    -------
    depth, vp, vs : arrays (km, km/s, km/s)
    """
    layers = load_taup_model(model, build_dir).model.s_mod.v_mod.layers
    depth, vp, vs = [], [], []
    for layer in layers:
        if max_depth is not None and layer["top_depth"] > max_depth:
            break
        depth += [layer["top_depth"], layer["bot_depth"]]
        vp += [layer["top_p_velocity"], layer["bot_p_velocity"]]
        vs += [layer["top_s_velocity"], layer["bot_s_velocity"]]
    return np.array(depth), np.array(vp), np.array(vs)


# ------------------------------------------------------------------ #
# Naming                                                               #
# ------------------------------------------------------------------ #

def station_key(network, station):
    return f"{network}.{station}"


def make_event_id(origin_time, used=None):
    """
    Readable event identifier from its origin time, e.g. '20230115T103012'.
    If ``used`` (a set) already contains it, a suffix _2, _3 ... is added; the id is added to ``used``.
    """
    base = origin_time.strftime("%Y%m%dT%H%M%S")
    event_id = base
    if used is not None:
        n = 2
        while event_id in used:
            event_id = f"{base}_{n}"
            n += 1
        used.add(event_id)
    return event_id


def match_any(name, patterns):
    """True if no patterns are given or ``name`` matches one of the shell-style patterns."""
    if not patterns:
        return True
    if isinstance(patterns, str):
        patterns = [p.strip() for p in patterns.split(",") if p.strip()]
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


# ------------------------------------------------------------------ #
# Reject list                                                          #
# ------------------------------------------------------------------ #

def read_reject_file(path):
    """
    Read a reject list. One entry per line, '#' starts a comment:

        NET.STA EVENT_ID     reject that receiver function
        NET.STA              reject the whole station
        EVENT_ID             reject that event at every station

    Wildcards (*, ?) are accepted in both fields.

    Returns
    -------
    list of (station_pattern or None, event_pattern or None)
    """
    rules = []
    if not path:
        return rules
    with open(os.path.expanduser(path)) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                rules.append((parts[0], parts[1]))
            elif "." in parts[0]:
                rules.append((parts[0], None))
            else:
                rules.append((None, parts[0]))
    return rules


def is_rejected(sta_key, event_id, rules):
    for sta_pat, ev_pat in rules:
        sta_ok = sta_pat is None or fnmatch.fnmatchcase(sta_key, sta_pat)
        ev_ok = ev_pat is None or fnmatch.fnmatchcase(event_id, ev_pat)
        if sta_ok and ev_ok:
            return True
    return False


# ------------------------------------------------------------------ #
# Receiver-function file (rfs.h5)                                      #
# ------------------------------------------------------------------ #

class RFRecord:
    """One receiver function read from rfs.h5."""

    __slots__ = ("station", "event_id", "data", "components", "delta", "tshift", "attrs")

    def __init__(self, station, event_id, data, components, delta, tshift, attrs):
        self.station = station
        self.event_id = event_id
        self.data = data              # (ncomp, npts)
        self.components = components  # e.g. ['R', 'T']
        self.delta = delta
        self.tshift = tshift
        self.attrs = attrs

    @property
    def rf(self):
        """Main (radial / Q) receiver function."""
        return self.data[0]

    def component(self, comp):
        return self.data[self.components.index(comp)]

    @property
    def time(self):
        return -self.tshift + np.arange(self.data.shape[1]) * self.delta

    @property
    def accepted(self):
        return bool(self.attrs.get("accepted", True))

    @property
    def baz(self):
        return float(self.attrs["baz"])

    @property
    def distance(self):
        return float(self.attrs["dist_degrees"])

    @property
    def ray_param(self):
        """Ray parameter in s/deg."""
        return float(self.attrs["ray_param"])


def _decode(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray) and value.dtype.kind in ("S", "O"):
        return [v.decode() if isinstance(v, bytes) else v for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_rf_file(path, stations=None, accepted_only=False):
    """
    Read rfs.h5.

    Returns
    -------
    info : dict
        Root attributes (settings used by rf_compute).
    stations : dict
        {'NET.STA': {'stla', 'stlo', 'stel', 'rfs': [RFRecord, ...]}}
    """
    info = {}
    out = {}
    with h5py.File(path, "r") as h5:
        info = {k: _decode(v) for k, v in h5.attrs.items()}
        if "settings" in info:
            try:
                info["settings"] = json.loads(info["settings"])
            except (TypeError, ValueError):
                pass
        for sta in sorted(h5.keys()):
            if not match_any(sta, stations):
                continue
            g = h5[sta]
            entry = {"stla": float(g.attrs["stla"]), "stlo": float(g.attrs["stlo"]),
                     "stel": float(g.attrs["stel"]), "rfs": []}
            for ev in sorted(g.keys()):
                d = g[ev]
                attrs = {k: _decode(v) for k, v in d.attrs.items()}
                rec = RFRecord(sta, ev, np.atleast_2d(d[()]).astype(np.float64),
                               list(attrs.get("components", ["R"])),
                               float(attrs["delta"]), float(attrs["tshift"]), attrs)
                if accepted_only and not rec.accepted:
                    continue
                entry["rfs"].append(rec)
            out[sta] = entry
    return info, out


def to_attr(value):
    """Convert a value to something h5py can store as an attribute."""
    if value is None:
        return "None"
    if isinstance(value, (dict, list, tuple)) and not (
            isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value)):
        return json.dumps(value)
    return value
