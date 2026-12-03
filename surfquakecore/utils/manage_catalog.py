# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: manage_catalog.py
# Program: surfQuake & ISP
# Date: February 2024 (rewritten December 2026)
# Purpose: Manage Catalog
# Author: Roberto Cabieces & Thiago C. Junqueira
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------

"""
Build an ObsPy / QuakeML catalog from the outputs of the SurfQuake modules and write it in a readable text form.

Inputs joined by :class:`BuildCatalog` (all but the locations are optional):

* NonLinLoc ``*.hyp`` files (``surfquake locate``)  -> origins, arrivals and picks
* source summary (``surfquake source``)             -> ML and Mw magnitudes
* MTI summary, ``summary_mti.txt`` (``surfquake mti``) -> moment tensor focal mechanism, centroid and Mw
* FOCMEC catalog, ``focmec_catalog.txt`` (``surfquake focmec``) -> first-polarity focal mechanism

Every table is matched to the hypocenters by the nearest origin time within a tolerance (seconds).
When an event has both a moment tensor and a first-polarity mechanism, the moment tensor is the preferred one.

The QuakeML written is self-contained: everything SurfQuake needs that QuakeML has no field for is kept in
``extra`` attributes of the ``surfquake`` namespace (see :data:`SQ_NAMESPACE`), so the catalog can be read back
with :func:`obspy.read_events` (e.g. by :class:`WriteCatalog` or a map plot) without the pickle.

Everything done is reported in ``buildcatalog.log`` in the output folder.
"""

import logging
import math
import os
import pickle
from datetime import datetime
from typing import Optional, Union

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read_events
from obspy.core.event import (Axis, Catalog, CreationInfo, Event, FocalMechanism, Magnitude,
                              MomentTensor, NodalPlane, NodalPlanes, Origin, PrincipalAxes, QuantityError,
                              ResourceIdentifier, Tensor)
from obspy.core.util import AttribDict
from obspy.geodetics import degrees2kilometers, gps2dist_azimuth

from surfquakecore.utils import read_nll_performance
from surfquakecore.utils.nll_org_errors import computeOriginErrors

SQ_NAMESPACE = "http://surfquake.org/xmlns/catalog/1.0"
SQ_PREFIX = "surfquake"

METHOD_SOURCESPEC = "smi:surfquake/method/sourcespec"
METHOD_MTI = "smi:surfquake/method/bayesian_isola"
METHOD_FOCMEC = "smi:surfquake/method/focmec"

CATALOG_QUAKEML = "catalog.xml"
CATALOG_PICKLE = "catalog_obj.pkl"
CATALOG_LOG = "buildcatalog.log"

# extension for the optional extra format requested by the user
_FORMAT_EXT = {"QUAKEML": "xml", "SC3ML": "sc3ml", "NORDIC": "nordic", "CNV": "cnv", "JSON": "json",
               "NLLOC_OBS": "obs", "ZMAP": "zmap", "KML": "kml", "CMTSOLUTION": "cmt", "SHAPEFILE": "shp",
               "SCARDEC": "scardec", "FNETMT": "fnetmt"}

# formats accepted for the date_id of the summaries (source writes the first one, MTI and FOCMEC the second)
_TIME_FORMATS = ("%m/%d/%Y, %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                 "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y, %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S.%f", "%m/%d/%Y, %H:%M:%S")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _num(value) -> Optional[float]:
    """float(value), or None for empty / NaN / non numeric values."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_time(value) -> Optional[UTCDateTime]:
    """UTCDateTime from the date_id of any SurfQuake summary, or None."""
    if value is None:
        return None
    if isinstance(value, UTCDateTime):
        return value
    if isinstance(value, datetime):
        return UTCDateTime(value)
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    for fmt in _TIME_FORMATS:
        try:
            return UTCDateTime(datetime.strptime(text, fmt))
        except ValueError:
            continue
    try:
        return UTCDateTime(text)
    except Exception:
        return None


def set_extra(obj, key, value):
    """Store a value that QuakeML has no field for, in the surfquake namespace (survives QuakeML write/read)."""
    if value is None:
        return
    if not hasattr(obj, "extra") or obj.extra is None:
        obj.extra = AttribDict()
    obj.extra[key] = {"value": value, "namespace": SQ_NAMESPACE}


def get_extra(obj, key, cast=float, default=None):
    """Read back a value stored with :func:`set_extra` (also after a QuakeML round trip, where it is text)."""
    extra = getattr(obj, "extra", None)
    if not extra or key not in extra:
        return default
    item = extra[key]
    value = item.get("value") if isinstance(item, (dict, AttribDict)) else item
    if cast is None:
        return value
    try:
        return cast(value)
    except (TypeError, ValueError):
        return default


def preferred_origin(ev: Event) -> Optional[Origin]:
    origin = ev.preferred_origin()
    if origin is None and len(ev.origins) > 0:
        origin = ev.origins[0]
    return origin


def preferred_magnitude(ev: Event) -> Optional[Magnitude]:
    mag = ev.preferred_magnitude()
    if mag is None:
        valid = [m for m in ev.magnitudes if _num(m.mag) is not None]
        mag = valid[0] if valid else None
    return mag


def preferred_focal_mechanism(ev: Event) -> Optional[FocalMechanism]:
    fm = ev.preferred_focal_mechanism()
    if fm is None and len(ev.focal_mechanisms) > 0:
        fm = ev.focal_mechanisms[0]
    return fm


def mechanism_kind(fm: FocalMechanism) -> str:
    """'MTI', 'FOCMEC' or 'UNKNOWN'."""
    method = str(fm.method_id) if fm.method_id else ""
    if method == METHOD_MTI or fm.moment_tensor is not None:
        return "MTI"
    if method == METHOD_FOCMEC:
        return "FOCMEC"
    return "UNKNOWN"


def _read_table(path: str) -> pd.DataFrame:
    """SurfQuake summaries are ';' separated; fall back to sniffing the separator."""
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


class _TimeTable:
    """
    Rows of a summary table matched to hypocenters by the nearest date_id within ``tolerance`` seconds.
    Keeps track of which rows were used, to report rows matched to no event or to more than one.
    """

    def __init__(self, df: pd.DataFrame, label: str, tolerance: float, logger: logging.Logger,
                 lat_col=None, lon_col=None, time_col="date_id"):
        self.label = label
        self.tolerance = float(tolerance)
        self.log = logger
        self.lat_col, self.lon_col = lat_col, lon_col
        self.used = {}

        if time_col not in df.columns:
            raise ValueError(f"{label}: column '{time_col}' not found (columns: {', '.join(df.columns)})")

        rows, times = [], []
        for i, rec in df.iterrows():
            line = i + 2  # header is line 1
            t = parse_time(rec[time_col])
            if t is None:
                self.log.warning(f"{label}, line {line}: skipped, cannot read date_id '{rec[time_col]}'")
                continue
            rows.append((line, rec))
            times.append(t.timestamp)
        self.rows = rows
        self._times = np.array(times, dtype=float)
        self.log.info(f"{label}: {len(rows)} valid rows of {len(df)}")

    def __len__(self):
        return len(self.rows)

    def match(self, origin: Origin):
        """:return: (line in the file, row) of the closest row within the tolerance, or (None, None)."""
        if len(self.rows) == 0:
            return None, None
        diff = np.abs(self._times - origin.time.timestamp)
        inside = np.flatnonzero(diff <= self.tolerance)
        if inside.size == 0:
            closest = int(np.argmin(diff))
            self.log.debug(f"  {self.label}: no row within {self.tolerance:g} s "
                           f"(closest is line {self.rows[closest][0]}, {diff[closest]:.3f} s away)")
            return None, None
        best = int(inside[np.argmin(diff[inside])])
        line, rec = self.rows[best]
        if inside.size > 1:
            self.log.warning(f"  {self.label}: {inside.size} rows within {self.tolerance:g} s of {origin.time}, "
                             f"using the closest (line {line})")
        msg = f"  {self.label}: matched line {line}, dt = {diff[best]:.3f} s"
        if self.lat_col and self.lon_col:
            lat, lon = _num(rec.get(self.lat_col)), _num(rec.get(self.lon_col))
            if lat is not None and lon is not None and origin.latitude is not None:
                dist_km = gps2dist_azimuth(origin.latitude, origin.longitude, lat, lon)[0] * 1e-3
                msg += f", epicentral offset = {dist_km:.2f} km"
                if dist_km > 50.0:
                    self.log.warning(f"  {self.label}: line {line} matched by time but its epicentre is "
                                     f"{dist_km:.1f} km away from the hypocenter")
        self.log.info(msg)
        self.used.setdefault(line, []).append(str(origin.time))
        return line, rec

    def report(self):
        for line, _ in self.rows:
            if line not in self.used:
                self.log.warning(f"{self.label}: line {line} was not matched to any event")
            elif len(self.used[line]) > 1:
                self.log.warning(f"{self.label}: line {line} was matched to {len(self.used[line])} events: "
                                 f"{', '.join(self.used[line])}")


def _make_logger(output_path: str, verbose: bool) -> logging.Logger:
    logger = logging.getLogger(f"surfquake.buildcatalog.{id(output_path)}.{datetime.now().timestamp()}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    file_handler = logging.FileHandler(os.path.join(output_path, CATALOG_LOG), mode="w")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    console = logging.StreamHandler()
    console.setLevel(logging.INFO if verbose else logging.WARNING)
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(console)
    return logger


def _close_logger(logger: logging.Logger):
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# BuildCatalog
# ---------------------------------------------------------------------------
class BuildCatalog:
    def __init__(self, loc_folder, output_path, format="QUAKEML", source_summary_file=None, mti_summary_file=None,
                 focmec_catalog_file=None, time_tolerance=2.0, verbose=True):

        """
        BuildCatalog joins the outputs of the SurfQuake modules into one catalog.

        Attributes:
        - loc_folder (str): folder with the NonLinLoc location files (*.hyp), searched recursively
        - output_path (str): folder where catalog.xml (QuakeML), catalog_obj.pkl, the optional extra format and
          buildcatalog.log are written
        - format (str): extra output format, https://docs.obspy.org/packages/autogen/obspy.core.event.Catalog.write.html
          (QuakeML is always written)
        - source_summary_file (str): output summary of the source module (ML, Mw)
        - mti_summary_file (str): summary_mti.txt of the mti module (moment tensor)
        - focmec_catalog_file (str): focmec_catalog.txt of the focmec module (first-polarity focal mechanism)
        - time_tolerance (float): maximum seconds between the hypocenter origin time and the date_id of a summary row
        - verbose (bool): print the progress (the log file always has everything)

        Methods:
        - build_catalog_loc(): builds the catalog, writes it and returns it
        """

        self.loc_folder = loc_folder
        self.output_path = output_path
        self.format = (format or "QUAKEML").upper()
        self.source_summary_file = source_summary_file
        self.mti_summary_file = mti_summary_file
        self.focmec_catalog_file = focmec_catalog_file
        self.time_tolerance = float(time_tolerance)
        self.verbose = verbose
        self.log = None

        if self.time_tolerance < 0:
            raise ValueError("time_tolerance must be >= 0 s")
        if not loc_folder or not os.path.isdir(loc_folder):
            raise FileNotFoundError(f"Locations folder not found: {loc_folder}")
        for label, path in (("source summary", source_summary_file), ("MTI summary", mti_summary_file),
                            ("FOCMEC catalog", focmec_catalog_file)):
            if path is not None and not os.path.isfile(path):
                raise FileNotFoundError(f"{label} file not found: {path}")
        os.makedirs(output_path, exist_ok=True)

    # ---- inputs -------------------------------------------------------------
    def _list_hyp_files(self):
        """NonLinLoc event files: *.hyp, without the summary (*sum*), last.hyp and macOS '._' files."""
        selected = []
        for top_dir, _, files in os.walk(self.loc_folder):
            for name in files:
                path = os.path.join(top_dir, name)
                if not name.endswith(".hyp"):
                    self.log.debug(f"ignored (not *.hyp): {path}")
                elif name.startswith("._") or name == "last.hyp" or "sum" in name:
                    self.log.info(f"ignored (summary / last / hidden file): {path}")
                elif not read_nll_performance.is_nlloc_hyp(path):
                    self.log.warning(f"ignored (not a NonLinLoc hyp file): {path}")
                else:
                    selected.append(path)
        selected.sort()
        return selected

    def _read_locations(self) -> Catalog:
        files = self._list_hyp_files()
        self.log.info(f"{len(files)} hyp files found in {self.loc_folder}")
        catalog = Catalog()
        for path in files:
            try:
                cat = read_nll_performance.read_nlloc_hyp_ISP(path)
            except Exception as error:
                self.log.error(f"cannot read {path}: {type(error).__name__}: {error}")
                continue
            for ev in cat:
                origin = preferred_origin(ev)
                if origin is None or origin.time is None or origin.latitude is None:
                    self.log.error(f"{path}: event without a valid origin, skipped")
                    continue
                set_extra(ev, "hyp_file", os.path.basename(path))
                # the hyp reader keeps the distance only in custom attributes: fill the QuakeML field
                for arrival in origin.arrivals:
                    if arrival.distance is None and getattr(arrival, "distance_degrees", None) is not None:
                        arrival.distance = arrival.distance_degrees
                catalog.append(ev)
                self.log.debug(f"read {path}: {origin.time} lat {origin.latitude:.4f} lon {origin.longitude:.4f} "
                               f"depth {origin.depth * 1e-3:.2f} km, {len(origin.arrivals)} arrivals")

        catalog.events.sort(key=lambda e: preferred_origin(e).time)
        return self._drop_duplicates(catalog)

    def _drop_duplicates(self, catalog: Catalog) -> Catalog:
        """Same hypocenter read twice (e.g. a copy of a hyp file): keep the first one."""
        kept = Catalog()
        last = None
        for ev in catalog:
            o = preferred_origin(ev)
            if last is not None:
                lo = preferred_origin(last)
                if abs(o.time - lo.time) < 0.01 and abs(o.latitude - lo.latitude) < 1e-4 \
                        and abs(o.longitude - lo.longitude) < 1e-4:
                    self.log.warning(f"duplicated hypocenter {o.time}: {get_extra(ev, 'hyp_file', str)} dropped, "
                                     f"{get_extra(last, 'hyp_file', str)} kept")
                    continue
                if abs(o.time - lo.time) <= self.time_tolerance:
                    self.log.warning(f"events {lo.time} and {o.time} are closer than the time tolerance "
                                     f"({self.time_tolerance:g} s): their summary rows may be ambiguous")
            kept.append(ev)
            last = ev
        return kept

    def _load_table(self, path, label, **kwargs):
        if path is None:
            return None
        try:
            df = _read_table(path)
        except Exception as error:
            self.log.error(f"cannot read the {label} {path}: {type(error).__name__}: {error}")
            return None
        if len(df) == 0:
            self.log.warning(f"{label} {path} is empty")
            return None
        try:
            return _TimeTable(df, label, self.time_tolerance, self.log, **kwargs)
        except Exception as error:
            self.log.error(f"{label} {path}: {error}")
            return None

    # ---- builders ----------------------------------------------------------
    def _add_source(self, ev: Event, origin: Origin, rec) -> int:
        added = 0
        for mag_type, col, err_col in (("ML", "ML", "ML_error"), ("Mw", "Mw", "Mw_error")):
            value = _num(rec.get(col))
            if value is None:
                self.log.info(f"  source: {mag_type} not available")
                continue
            mag = Magnitude(mag=value, magnitude_type=mag_type, origin_id=origin.resource_id,
                            method_id=ResourceIdentifier(METHOD_SOURCESPEC),
                            creation_info=CreationInfo(author="surfquake source", creation_time=UTCDateTime()))
            error = _num(rec.get(err_col))
            if error is not None:
                mag.mag_errors = QuantityError(uncertainty=error)
            ev.magnitudes.append(mag)
            added += 1
        # source parameters that QuakeML has no place for
        for col in ("Mo", "radius", "Er", "ssd", "fc", "t_star", "Qo", "sigma_a"):
            set_extra(ev, f"source_{col}", _num(rec.get(col)))
        return added

    def _add_mti(self, ev: Event, origin: Origin, rec) -> bool:
        strike, dip, rake = (_num(rec.get(c)) for c in ("plane_1_strike", "plane_1_dip", "plane_1_slip_rake"))
        components = [_num(rec.get(c)) for c in ("mrr", "mtt", "mpp", "mrt", "mrp", "mtp")]
        if None in (strike, dip, rake) and None in components:
            self.log.warning("  MTI: row without nodal planes nor tensor, skipped")
            return False

        creation = CreationInfo(author="surfquake mti", creation_time=UTCDateTime())

        # centroid as a second origin (the hypocenter stays the preferred origin)
        centroid = None
        c_lat, c_lon, c_depth = (_num(rec.get(c)) for c in ("c_lat", "c_longs", "c_depths"))
        c_time = parse_time(rec.get("c_date"))
        if None not in (c_lat, c_lon, c_depth):
            centroid = Origin(time=c_time or origin.time, latitude=c_lat, longitude=c_lon, depth=c_depth * 1e3,
                              origin_type="centroid", method_id=ResourceIdentifier(METHOD_MTI),
                              creation_info=creation)
            ev.origins.append(centroid)

        mt = MomentTensor(method_id=ResourceIdentifier(METHOD_MTI), category="regional", inversion_type="general",
                          derived_origin_id=(centroid or origin).resource_id, creation_info=creation)
        if None not in components:
            mt.tensor = Tensor(m_rr=components[0], m_tt=components[1], m_pp=components[2],
                               m_rt=components[3], m_rp=components[4], m_tp=components[5])
        mt.scalar_moment = _num(rec.get("mo"))
        dc, clvd, iso = (_num(rec.get(c)) for c in ("dc", "clvd", "isotropic_component"))
        # SurfQuake gives percentages, QuakeML wants fractions
        mt.double_couple = dc / 100.0 if dc is not None else None
        mt.clvd = clvd / 100.0 if clvd is not None else None
        mt.iso = iso / 100.0 if iso is not None else None
        mt.variance_reduction = _num(rec.get("vr"))  # already in percent
        set_extra(mt, "condition_number", _num(rec.get("cn")))
        set_extra(mt, "rupture_length_km", _num(rec.get("rupture_legth", rec.get("rupture_length"))))

        mw = _num(rec.get("mw"))
        if mw is not None:
            mag = Magnitude(mag=mw, magnitude_type="Mw", origin_id=(centroid or origin).resource_id,
                            method_id=ResourceIdentifier(METHOD_MTI), creation_info=creation)
            ev.magnitudes.append(mag)
            mt.moment_magnitude_id = mag.resource_id

        fm = FocalMechanism(method_id=ResourceIdentifier(METHOD_MTI), triggering_origin_id=origin.resource_id,
                            moment_tensor=mt, creation_info=creation, evaluation_mode="automatic")
        if None not in (strike, dip, rake):
            plane_2 = None
            s2, d2, r2 = (_num(rec.get(c)) for c in ("plane_2_strike", "plane_2_dip", "plane_2_slip_rake"))
            if None not in (s2, d2, r2):
                plane_2 = NodalPlane(strike=s2, dip=d2, rake=r2)
            fm.nodal_planes = NodalPlanes(nodal_plane_1=NodalPlane(strike=strike, dip=dip, rake=rake),
                                          nodal_plane_2=plane_2, preferred_plane=1)
        ev.focal_mechanisms.append(fm)
        return True

    def _add_focmec(self, ev: Event, origin: Origin, rec) -> bool:
        strike, dip, rake = (_num(rec.get(c)) for c in ("plane_1_strike", "plane_1_dip", "plane_1_slip_rake"))
        if None in (strike, dip, rake):
            self.log.warning("  FOCMEC: row without a valid plane 1, skipped")
            return False
        plane_2 = None
        s2, d2, r2 = (_num(rec.get(c)) for c in ("plane_2_strike", "plane_2_dip", "plane_2_slip_rake"))
        if None not in (s2, d2, r2):
            plane_2 = NodalPlane(strike=s2, dip=d2, rake=r2)

        fm = FocalMechanism(method_id=ResourceIdentifier(METHOD_FOCMEC), triggering_origin_id=origin.resource_id,
                            evaluation_mode="automatic",
                            creation_info=CreationInfo(author="surfquake focmec", creation_time=UTCDateTime()))
        fm.nodal_planes = NodalPlanes(nodal_plane_1=NodalPlane(strike=strike, dip=dip, rake=rake),
                                      nodal_plane_2=plane_2, preferred_plane=1)
        p_tr, p_pl, t_tr, t_pl = (_num(rec.get(c)) for c in ("P_axis_trend", "P_axis_plunge",
                                                              "T_axis_trend", "T_axis_plunge"))
        if None not in (p_tr, p_pl, t_tr, t_pl):
            # FOCMEC gives orientations only: length 0 (QuakeML requires the element)
            fm.principal_axes = PrincipalAxes(p_axis=Axis(azimuth=p_tr, plunge=p_pl, length=0.0),
                                              t_axis=Axis(azimuth=t_tr, plunge=t_pl, length=0.0))
        n_pol = _num(rec.get("number_of_polarities"))
        fm.station_polarity_count = int(n_pol) if n_pol is not None else None
        fm.misfit = _num(rec.get("misfit"))
        fm.azimuthal_gap = _num(rec.get("azimuthal_gap"))
        n_sol, n_best = _num(rec.get("number_of_solutions")), _num(rec.get("number_of_best_solutions"))
        set_extra(fm, "number_of_solutions", int(n_sol) if n_sol is not None else None)
        set_extra(fm, "number_of_best_solutions", int(n_best) if n_best is not None else None)
        set_extra(fm, "axes_spread", _num(rec.get("axes_spread")))
        ev.focal_mechanisms.append(fm)
        return True

    @staticmethod
    def _set_preferred(ev: Event):
        # magnitude: Mw (MTI) > Mw (source) > ML
        def pick_mag(mag_type, method):
            for m in ev.magnitudes:
                if m.magnitude_type == mag_type and str(m.method_id) == method:
                    return m
            return None

        mag = pick_mag("Mw", METHOD_MTI) or pick_mag("Mw", METHOD_SOURCESPEC) or pick_mag("ML", METHOD_SOURCESPEC)
        if mag is not None:
            ev.preferred_magnitude_id = mag.resource_id
        # focal mechanism: MTI > FOCMEC
        mti = [fm for fm in ev.focal_mechanisms if mechanism_kind(fm) == "MTI"]
        foc = [fm for fm in ev.focal_mechanisms if mechanism_kind(fm) == "FOCMEC"]
        if mti or foc:
            ev.preferred_focal_mechanism_id = (mti or foc)[0].resource_id

    def _merge_info(self, catalog: Catalog) -> Catalog:
        source = self._load_table(self.source_summary_file, "source summary", lat_col="lats", lon_col="longs")
        mti = self._load_table(self.mti_summary_file, "MTI summary", lat_col="lat", lon_col="long")
        focmec = self._load_table(self.focmec_catalog_file, "FOCMEC catalog", lat_col="latitude",
                                  lon_col="longitude")
        counts = {"magnitudes": 0, "mti": 0, "focmec": 0}

        for i, ev in enumerate(catalog):
            origin = preferred_origin(ev)
            self.log.info(f"event {i + 1}: {origin.time} lat {origin.latitude:.4f} lon {origin.longitude:.4f} "
                          f"depth {origin.depth * 1e-3:.2f} km ({get_extra(ev, 'hyp_file', str)})")
            if source is not None:
                _, rec = source.match(origin)
                if rec is not None and self._add_source(ev, origin, rec) > 0:
                    counts["magnitudes"] += 1
            if mti is not None:
                _, rec = mti.match(origin)
                if rec is not None and self._add_mti(ev, origin, rec):
                    counts["mti"] += 1
            if focmec is not None:
                _, rec = focmec.match(origin)
                if rec is not None and self._add_focmec(ev, origin, rec):
                    counts["focmec"] += 1
            self._set_preferred(ev)

        for table in (source, mti, focmec):
            if table is not None:
                table.report()
        self.counts = counts
        return catalog

    # ---- main --------------------------------------------------------------
    def build_catalog_loc(self) -> Catalog:
        """Build the catalog, write catalog.xml, catalog_obj.pkl (and the extra format) and return it."""
        self.log = _make_logger(self.output_path, self.verbose)
        try:
            self.log.info(f"buildcatalog started: locations {self.loc_folder}")
            self.log.info(f"source summary: {self.source_summary_file}; MTI summary: {self.mti_summary_file}; "
                          f"FOCMEC catalog: {self.focmec_catalog_file}; time tolerance {self.time_tolerance:g} s")
            catalog = self._read_locations()
            if len(catalog) == 0:
                self.log.error("no event could be read: catalog not written")
                return catalog

            catalog = self._merge_info(catalog)
            catalog.creation_info = CreationInfo(author="surfquake buildcatalog", creation_time=UTCDateTime())
            catalog.description = "SurfQuake catalog"
            self._write(catalog)

            self.log.info(f"summary: {len(catalog)} events, {self.counts['magnitudes']} with source magnitudes, "
                          f"{self.counts['mti']} with moment tensor, {self.counts['focmec']} with FOCMEC mechanism")
            return catalog
        finally:
            self.log.info(f"log written to {os.path.join(self.output_path, CATALOG_LOG)}")
            _close_logger(self.log)

    def _write(self, catalog: Catalog):
        nsmap = {SQ_PREFIX: SQ_NAMESPACE}
        quakeml = os.path.join(self.output_path, CATALOG_QUAKEML)
        catalog.write(quakeml, format="QUAKEML", nsmap=nsmap)
        self.log.info(f"QuakeML catalog written to {quakeml}")

        pkl = os.path.join(self.output_path, CATALOG_PICKLE)
        with open(pkl, "wb") as file:
            pickle.dump(catalog, file)
        self.log.info(f"catalog object written to {pkl}")

        if self.format != "QUAKEML":
            extra = os.path.join(self.output_path, f"catalog.{_FORMAT_EXT.get(self.format, self.format.lower())}")
            try:
                catalog.write(extra, format=self.format)
                self.log.info(f"catalog written to {extra} ({self.format})")
            except Exception as error:
                self.log.error(f"cannot write the catalog as {self.format}: {type(error).__name__}: {error}")


# ---------------------------------------------------------------------------
# WriteCatalog
# ---------------------------------------------------------------------------
class WriteCatalog:
    def __init__(self, path_catalog, verbose=False):

        """
        WriteCatalog loads a catalog (catalog_obj.pkl or any ObsPy readable file such as catalog.xml), filters it
        and writes it in readable text.

        Attributes:
        - path_catalog (str): catalog_obj.pkl or catalog.xml written by BuildCatalog (or any QuakeML file)

        Methods:
        - filter_time_catalog(verbose=False, **kwargs): filter the catalog in a time span
        - filter_geographic_catalog(catalog, verbose=False, **kwargs): filter in space, depth and magnitude
        - write_catalog(catalog, format, output_path)
        - write_catalog_surf(catalog, output_path)
        """

        self.path_catalog = path_catalog
        self.catalog = Catalog()
        self.verbose = verbose
        self.__test_catalog()

    def show_help(self):

        """
        Display help for the WriteCatalog class.

        Usage:
        wc = WriteCatalog(catalog_path)
        help(wc.filter_time_catalog)
        help(wc.filter_geographic_catalog)
        catalog_filtered = wc.filter_time_catalog(starttime="30/01/2022, 00:00:00.0", endtime="20/02/2022, 00:00:00.0")

        catalog_filtered = wc.filter_geographic_catalog(catalog_filtered, lat_min=42.1, lat_max=43.0, lon_min=0.8, lon_max=1.5,
                                                        depth_min=-10, depth_max=20, mag_min=3.4, mag_max=3.9)
        wc.write_catalog_surf(catalog=catalog_filtered, output_path=output_path)
        """
        return self.__doc__

    def __test_catalog(self):
        if not os.path.isfile(self.path_catalog):
            raise FileNotFoundError(f"catalog file not found: {self.path_catalog}")
        errors = []
        try:
            catalog = pd.read_pickle(self.path_catalog)
            if not isinstance(catalog, Catalog):
                raise TypeError(f"the pickle holds a {type(catalog).__name__}, not a Catalog")
            self.catalog = catalog
        except Exception as error:
            errors.append(f"pickle: {type(error).__name__}: {error}")
            try:
                self.catalog = read_events(self.path_catalog)
            except Exception as error2:
                errors.append(f"read_events: {type(error2).__name__}: {error2}")
                raise ValueError(f"{self.path_catalog} is not a valid catalog ({'; '.join(errors)})")
        if self.verbose:
            print(self.catalog.__str__(print_all=True))
            print("Loaded Catalog")

    # ---- filters -----------------------------------------------------------
    @staticmethod
    def _time_arg(value, date_format):
        if value is None or value == [] or value == "":
            return None
        if isinstance(value, (UTCDateTime, datetime)):
            return UTCDateTime(value)
        try:
            return UTCDateTime(datetime.strptime(value, date_format))
        except ValueError:
            t = parse_time(value)
            if t is None:
                raise ValueError(f"cannot read the time '{value}', use the format {date_format}")
            return t

    def filter_time_catalog(self, verbose=False, **kwargs):

        """
        Filter the catalog read in the class instantiation (preferred origin of each event)
        verbose: bool:
        **kwargs
        starttime :str: starttime in format %d/%m/%Y, %H:%M:%S.%f (or UTCDateTime). None: no lower limit
        endtime :str: endtime in format %d/%m/%Y, %H:%M:%S.%f (or UTCDateTime). None: no upper limit
        example:
        wc = WriteCatalog(catalog_path)
        catalog_filtered = wc.filter_time_catalog(starttime="30/01/2022, 00:00:00.0",
        endtime="20/02/2022, 00:00:00.0")
        return :catalog obj:
        """

        date_format = "%d/%m/%Y, %H:%M:%S.%f"
        catalog = kwargs.pop("catalog", None) or self.catalog
        starttime = self._time_arg(kwargs.pop('starttime', None), date_format)
        endtime = self._time_arg(kwargs.pop('endtime', None), date_format)

        catalog_filtered = Catalog()
        for ev in catalog:
            origin = preferred_origin(ev)
            if origin is None or origin.time is None:
                continue
            if (starttime is None or origin.time >= starttime) and (endtime is None or origin.time <= endtime):
                catalog_filtered.append(ev)

        if len(catalog_filtered) == 0:
            print("Check if there is events in catalog time span or the format is valid , ", date_format)
        if verbose:
            print(catalog_filtered.__str__(print_all=True))
            print("Filtered Catalog in time")
        return catalog_filtered

    def filter_geographic_catalog(self, catalog: Union[Catalog, None], verbose=False, **kwargs):

        """
        Filter the catalog read in the class instantiation or the catalog given (preferred origin and
        preferred magnitude of each event). A bound left to None is not applied.
        If mag_min or mag_max is given, events without magnitude are left out.

        lat_min, lat_max, lon_min, lon_max: float
        depth_min, depth_max: float: km
        mag_min, mag_max: float

        return :catalog obj:
        """

        if catalog is None:
            catalog = self.catalog

        bounds = {k: kwargs.pop(k, None) for k in ("lat_min", "lat_max", "lon_min", "lon_max",
                                                   "depth_min", "depth_max", "mag_min", "mag_max")}
        for key, value in bounds.items():
            if value is not None and _num(value) is None:
                raise ValueError(f"{key} must be a number, got {value!r}")
            bounds[key] = _num(value)
        for low, high in (("lat_min", "lat_max"), ("lon_min", "lon_max"), ("depth_min", "depth_max"),
                          ("mag_min", "mag_max")):
            if bounds[low] is not None and bounds[high] is not None and bounds[low] > bounds[high]:
                raise ValueError(f"{low} ({bounds[low]}) is larger than {high} ({bounds[high]})")

        def inside(value, low, high):
            if bounds[low] is None and bounds[high] is None:
                return True
            if value is None:
                return False
            return (bounds[low] is None or value >= bounds[low]) and (bounds[high] is None or value <= bounds[high])

        catalog_filtered = Catalog()
        for ev in catalog:
            origin = preferred_origin(ev)
            if origin is None:
                continue
            depth = origin.depth * 1e-3 if origin.depth is not None else None
            mag = preferred_magnitude(ev)
            magnitude = _num(mag.mag) if mag is not None else None
            if inside(origin.latitude, "lat_min", "lat_max") and inside(origin.longitude, "lon_min", "lon_max") \
                    and inside(depth, "depth_min", "depth_max") and inside(magnitude, "mag_min", "mag_max"):
                catalog_filtered.append(ev)

        if verbose:
            print(catalog_filtered.__str__(print_all=True))
            print("Filtered Catalog in space and magnitude")
        return catalog_filtered

    # ---- writers -----------------------------------------------------------
    def write_catalog(self, catalog: Catalog, format: str, output_path: str):
        """Write the catalog in any ObsPy format to the folder output_path, plus catalog_obj.pkl."""
        if catalog is None:
            catalog = self.catalog
        os.makedirs(output_path, exist_ok=True)
        format = (format or "QUAKEML").upper()
        catalog_file_name = os.path.join(output_path, f"catalog.{_FORMAT_EXT.get(format, format.lower())}")
        if format == "QUAKEML":
            catalog.write(filename=catalog_file_name, format=format, nsmap={SQ_PREFIX: SQ_NAMESPACE})
        else:
            catalog.write(filename=catalog_file_name, format=format)
        catalog_file_name_pkl = os.path.join(output_path, CATALOG_PICKLE)
        with open(catalog_file_name_pkl, 'wb') as file:
            pickle.dump(catalog, file)
        print("Catalog saved at ", catalog_file_name, " format ", format)

    @staticmethod
    def _f(value, spec, scale=1.0):
        number = _num(value)
        return "NaN" if number is None else format(number * scale, spec)

    @staticmethod
    def _arrival_rows(ev: Event, origin: Origin):
        """Arrival fields, from the hyp reader attributes (pickle) or from the picks (QuakeML)."""
        picks = {str(p.resource_id): p for p in ev.picks}
        rows = []
        for arrival in origin.arrivals:
            pick = picks.get(str(arrival.pick_id)) if arrival.pick_id is not None else None
            station = getattr(arrival, "station", None) or (pick.waveform_id.station_code
                                                            if pick and pick.waveform_id else None)
            date = getattr(arrival, "date", None) or (pick.time if pick else None)
            polarity = getattr(arrival, "polarity", None)
            if polarity is None and pick is not None:
                polarity = {"positive": "U", "negative": "D"}.get(pick.polarity, "?")
            distance_km = getattr(arrival, "distance_km", None)
            if distance_km is None and _num(arrival.distance) is not None:
                distance_km = degrees2kilometers(arrival.distance)
            distance_deg = getattr(arrival, "distance_degrees", None)
            if distance_deg is None:
                distance_deg = arrival.distance
            rows.append({"station": station or "?", "phase": arrival.phase or "?", "polarity": polarity or "?",
                         "date": date.strftime("%d/%m/%Y %H:%M:%S.%f") if date is not None else "NaN",
                         "time_residual": arrival.time_residual, "distance_degrees": distance_deg,
                         "distance_km": distance_km, "azimuth": arrival.azimuth,
                         "takeoff_angle": arrival.takeoff_angle})
        return rows

    @classmethod
    def _mechanism_lines(cls, ev: Event, fm: FocalMechanism):
        f = cls._f
        kind = mechanism_kind(fm)
        preferred = " [preferred]" if ev.preferred_focal_mechanism_id == fm.resource_id else ""
        lines = []
        np_ = fm.nodal_planes
        planes = ""
        if np_ is not None and np_.nodal_plane_1 is not None:
            p1 = np_.nodal_plane_1
            planes = f"Nodal Plane 1: Strike {f(p1.strike, '.1f')} Dip {f(p1.dip, '.1f')} Rake {f(p1.rake, '.1f')}"
            if np_.nodal_plane_2 is not None:
                p2 = np_.nodal_plane_2
                planes += (f" | Nodal Plane 2: Strike {f(p2.strike, '.1f')} Dip {f(p2.dip, '.1f')} "
                           f"Rake {f(p2.rake, '.1f')}")

        if kind == "MTI" and fm.moment_tensor is not None:
            mt = fm.moment_tensor
            mw = None
            if mt.moment_magnitude_id is not None:
                for m in ev.magnitudes:
                    if m.resource_id == mt.moment_magnitude_id:
                        mw = m.mag
            lines.append(f"Moment Tensor Solution (MTI){preferred}:")
            lines.append(f"Mw {f(mw, '.2f')} Mo {f(mt.scalar_moment, '.2e')} Nm DC {f(mt.double_couple, '.1f', 100)} % "
                         f"CLVD {f(mt.clvd, '.1f', 100)} % ISO {f(mt.iso, '.1f', 100)} % "
                         f"variance_red {f(mt.variance_reduction, '.1f')} % "
                         f"cond_number {f(get_extra(mt, 'condition_number'), '.2f')}")
            centroid = None
            for o in ev.origins:
                if mt.derived_origin_id is not None and o.resource_id == mt.derived_origin_id \
                        and o.origin_type == "centroid":
                    centroid = o
            if centroid is not None:
                lines.append(f"Centroid: Date {centroid.time.strftime('%d/%m/%Y %H:%M:%S.%f')} "
                             f"Lat {f(centroid.latitude, '.4f')} Lon {f(centroid.longitude, '.4f')} "
                             f"Depth {f(centroid.depth, '.1f', 1e-3)} km")
            if planes:
                lines.append(planes)
            t = mt.tensor
            if t is not None:
                lines.append(f"Moment Tensor: mrr {f(t.m_rr, '.2e')} mtt {f(t.m_tt, '.2e')} mpp {f(t.m_pp, '.2e')} "
                             f"mrt {f(t.m_rt, '.2e')} mrp {f(t.m_rp, '.2e')} mtp {f(t.m_tp, '.2e')}")
        else:
            label = "First Polarity Mechanism (FOCMEC)" if kind == "FOCMEC" else "Focal Mechanism"
            lines.append(f"{label}{preferred}:")
            if planes:
                lines.append(planes)
            pa = fm.principal_axes
            if pa is not None and pa.p_axis is not None and pa.t_axis is not None:
                lines.append(f"P axis: Trend {f(pa.p_axis.azimuth, '.1f')} Plunge {f(pa.p_axis.plunge, '.1f')} "
                             f"| T axis: Trend {f(pa.t_axis.azimuth, '.1f')} Plunge {f(pa.t_axis.plunge, '.1f')}")
            lines.append(f"misfit {f(fm.misfit, '.3f')} polarities {fm.station_polarity_count} "
                         f"gap {f(fm.azimuthal_gap, '.1f')} solutions {get_extra(fm, 'number_of_solutions', int)} "
                         f"best_solutions {get_extra(fm, 'number_of_best_solutions', int)} "
                         f"axes_spread {f(get_extra(fm, 'axes_spread'), '.1f')} deg")
        return lines

    @staticmethod
    def _magnitude_source(mag: Magnitude) -> str:
        method = str(mag.method_id) if mag.method_id else ""
        return {METHOD_SOURCESPEC: "source", METHOD_MTI: "MTI"}.get(method, method or "?")

    def write_catalog_surf(self, catalog: Union[Catalog, None], output_path):

        """
        Writes in human language the catalog (or the catalog instantiated with the class if None):
        a table with one line per event, then one block per event with origin, magnitudes,
        focal mechanisms and arrivals. A field that is not available is written as NaN.
        """

        if catalog is None:
            catalog = self.catalog
        f = self._f
        events = [ev for ev in catalog if preferred_origin(ev) is not None]

        with open(output_path, 'w') as file:
            file.write(f"# SurfQuake catalog, {len(events)} events, written {UTCDateTime().strftime('%Y-%m-%d %H:%M:%S')} UTC\n")
            file.write("# min_dist / max_dist in degrees; error ellipse (smin, smax) at 90% confidence; "
                       "depth error 1-sigma (68%) from NonLinLoc.\n")
            file.write("#\n# Summary\n")
            file.write(f"{'#id':<5} {'date':<26} {'lat':>9} {'lon':>10} {'depth_km':>8} {'rms_s':>6} "
                       f"{'gap':>6} {'n_arr':>5} {'mag':>5} {'mag_type':>8} {'mag_from':>8} "
                       f"{'mech':>6} {'strike':>6} {'dip':>5} {'rake':>7}\n")
            for i, ev in enumerate(events):
                o = preferred_origin(ev)
                mag = preferred_magnitude(ev)
                fm = preferred_focal_mechanism(ev)
                plane = fm.nodal_planes.nodal_plane_1 if fm is not None and fm.nodal_planes else None
                quality = o.quality
                file.write(f"{i + 1:<5d} {o.time.strftime('%d/%m/%Y %H:%M:%S.%f'):<26} "
                           f"{f(o.latitude, '.4f'):>9} {f(o.longitude, '.4f'):>10} {f(o.depth, '.1f', 1e-3):>8} "
                           f"{f(quality.standard_error if quality else None, '.2f'):>6} "
                           f"{f(quality.azimuthal_gap if quality else None, '.1f'):>6} {len(o.arrivals):>5d} "
                           f"{f(mag.mag if mag else None, '.2f'):>5} "
                           f"{(mag.magnitude_type if mag else 'NaN') or 'NaN':>8} "
                           f"{self._magnitude_source(mag) if mag else 'NaN':>8} "
                           f"{mechanism_kind(fm) if fm else 'NaN':>6} "
                           f"{f(plane.strike if plane else None, '.0f'):>6} "
                           f"{f(plane.dip if plane else None, '.0f'):>5} "
                           f"{f(plane.rake if plane else None, '.0f'):>7}\n")
            file.write("\n\n")

            for i, ev in enumerate(events):
                origin = preferred_origin(ev)
                try:
                    smin, smax, ell_az, conf = self._ellipse(origin)
                except Exception:
                    smin = smax = ell_az = conf = None
                quality = origin.quality
                depth_error = origin.depth_errors.uncertainty if origin.depth_errors else None
                file.write(f"Event {i + 1}: Date {origin.time.strftime('%d/%m/%Y %H:%M:%S.%f')} "
                           f"rms {f(quality.standard_error if quality else None, '.2f')} s "
                           f"Lat {f(origin.latitude, '.4f')} Lon {f(origin.longitude, '.4f')} "
                           f"Depth {f(origin.depth, '.1f', 1e-3)} km +- {f(depth_error, '.1f', 1e-3)} "
                           f"min_dist {f(quality.minimum_distance if quality else None, '.3f')} "
                           f"max_dist {f(quality.maximum_distance if quality else None, '.3f')} "
                           f"smin {f(smin, '.1f')} km smax {f(smax, '.1f')} km ell_azimuth {f(ell_az, '.1f')} "
                           f"gap {f(quality.azimuthal_gap if quality else None, '.1f')} "
                           f"conf_lev {f(conf, '.1f')} %\n")

                magnitudes = [m for m in ev.magnitudes if _num(m.mag) is not None]
                if magnitudes:
                    for mag in magnitudes:
                        error = mag.mag_errors.uncertainty if mag.mag_errors else None
                        flag = " [preferred]" if ev.preferred_magnitude_id == mag.resource_id else ""
                        file.write(f"Magnitude: {mag.magnitude_type} {f(mag.mag, '.2f')} +- {f(error, '.2f')} "
                                   f"({self._magnitude_source(mag)}){flag}\n")
                else:
                    file.write("Magnitude: None\n")

                # preferred mechanism first
                fms = sorted(ev.focal_mechanisms, key=lambda m: m.resource_id != ev.preferred_focal_mechanism_id)
                for fm in fms:
                    for line in self._mechanism_lines(ev, fm):
                        file.write(line + "\n")

                file.write("station phase polarity date time time_residual distance_degrees "
                           "distance_km azimuth takeoff_angle\n")
                for row in self._arrival_rows(ev, origin):
                    file.write(f"{row['station']} {row['phase']} {row['polarity']} {row['date']} "
                               f"{f(row['time_residual'], '.2f')} {f(row['distance_degrees'], '.3f')} "
                               f"{f(row['distance_km'], '.1f')} {f(row['azimuth'], '.1f')} "
                               f"{f(row['takeoff_angle'], '.1f')}\n")
                file.write("\n\n")

    @staticmethod
    def _ellipse(origin: Origin):
        """Horizontal error ellipse at 90% from the NonLinLoc covariance (comment of the origin)."""
        _, _, ou = computeOriginErrors(origin)
        return (ou.min_horizontal_uncertainty, ou.max_horizontal_uncertainty,
                ou.azimuth_max_horizontal_uncertainty, ou.confidence_level)
