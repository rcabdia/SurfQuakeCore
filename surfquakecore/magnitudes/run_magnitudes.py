# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: run_magnitudes.py
# Program: surfQuake & ISP
# Date: January 2024
# Purpose: Manage Event Locator
# Author: Roberto Cabieces, Thiago C. Junqueira & Claudio Satriano
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------

import gc
import os
import tempfile

import pandas as pd
from obspy import read_events, UTCDateTime, Stream
from obspy.geodetics import gps2dist_azimuth, degrees2kilometers
from obspy.core.event import (Catalog, Event, Origin, ResourceIdentifier, FocalMechanism, NodalPlanes,
                              NodalPlane)

from sourcespec.ssp_read_traces import read_traces
from sourcespec.ssp_build_spectra import build_spectra
from sourcespec.ssp_plot_traces import plot_traces
from sourcespec.ssp_inversion import spectral_inversion
from sourcespec.ssp_radiated_energy import radiated_energy_and_apparent_stress
from sourcespec.ssp_local_magnitude import local_magnitude
from sourcespec.ssp_summary_statistics import compute_summary_statistics
from sourcespec.ssp_output import write_output, save_spectra
from sourcespec.ssp_residuals import spectral_residuals
from sourcespec.ssp_plot_spectra import plot_spectra
from sourcespec.ssp_plot_stacked_spectra import plot_stacked_spectra
from sourcespec.ssp_plot_params_stats import box_plots
from sourcespec.ssp_plot_stations import plot_stations
from sourcespec.ssp_html_report import html_report
import sourcespec.ssp_plot_traces as _ssp_plot_traces
import sourcespec.ssp_plot_spectra as _ssp_plot_spectra
import matplotlib.pyplot as plt

from surfquakecore.magnitudes.structures import SoursceSpecOptions, EventRecord
from surfquakecore.magnitudes.source_inputs import (read_earth_model, describe_earth_model, read_mechanisms,
                                                    MechanismTable, build_local_taup_model)
from surfquakecore.magnitudes.ssp_setup_mod import configure, setup_logging
from surfquakecore.magnitudes.ssp_wave_arrival_mod import (set_hyp_picks, clear_hyp_picks, get_pick_log,
                                                           get_hyp_pick_info, set_local_taup_model, pick_key)
from surfquakecore.magnitudes.ssp_process_traces_mod import process_traces
from surfquakecore.project.surf_project import SurfProject


def _reset_sourcespec_plot_state():
    """Reset the module-level plot state of SourceSpec before each event.

    SourceSpec is written to run one event per process: ssp_plot_traces and ssp_plot_spectra keep,
    as module globals, the list of figures already saved (by figure number / "<plottype>_<n>"),
    the bounding box of the first figure and the text positions. Automag runs every event in the
    same process, so without this reset the figure numbers saved for one event are skipped for the
    next ones (no traces/spectra plots, or only the extra pages), and the bounding box of the
    first event is reused for all the others.
    """
    if hasattr(_ssp_plot_traces, "SAVED_FIGURE_NUMBERS"):
        _ssp_plot_traces.SAVED_FIGURE_NUMBERS.clear()
    if hasattr(_ssp_plot_spectra, "SAVED_FIGURE_CODES"):
        _ssp_plot_spectra.SAVED_FIGURE_CODES.clear()
    for module in (_ssp_plot_traces, _ssp_plot_spectra):
        for name in ("BBOX", "STATION_TEXT_YPOS", "SNRATIO_TEXT_YPOS"):
            if hasattr(module, name):
                setattr(module, name, None)


class Automag:

    def __init__(self, project: SurfProject, locations_directory: str, inventory_path, source_config: str,
                 output_directory: str, scale: str, gui_mod=None, events_file: str = None,
                 earth_model_file: str = None, mechanisms_file: str = None, mechanism_tolerance: float = 2.0):

        """
        Manage SourceSpec program to estimate source parameters.
        :param project: SurfProject object.
        :param locations_directory: folder with NonLinLoc *.hyp files (use None if events_file is given).
        :param inventory_path: Path to metadata file.
        :param source_config: Path to source config file.
        :param output_directory: Path to output folder.
        :param scale: if regional waveforms will cut with small adapted time windows, else will be cut with a
        long time window
        :param gui_mod: optional dict of config parameters overriding the config file.
        :param events_file: csv/txt with columns origin_time, lat, lon, depth (km) and optionally event_id
        (use None if locations_directory is given).
        :param earth_model_file: optional layered model (columns top_depth_km, vp, vs, rho[kg/m3]). SourceSpec uses
        the layer at the depth of each hypocenter for the Vp, Vs and density at the source. It replaces vp_source,
        vs_source, rho_source, layer_top_depths and the *_stations values of the SourceSpec config file.
        :param mechanisms_file: optional table with date_id and plane_1_strike, plane_1_dip, plane_1_slip_rake
        (other columns are ignored). The hypocenter leads: each hypocenter takes the mechanism whose date_id is the
        closest to its origin time within mechanism_tolerance. Matched events use the radiation pattern from the
        focal mechanism (rp_from_focal_mechanism), the others keep the rpp/rps of the config file.
        :param mechanism_tolerance: maximum difference in seconds between hypocenter origin time and date_id.
        """

        self.project = project
        self.locations_directory = locations_directory
        self.events_file = events_file
        self.inventory_path = inventory_path
        self.output_directory = output_directory
        self.scale = scale
        self.gui_mod = gui_mod
        self.events = []
        self.files_path = None
        self.rename_list = []
        self._check_folders()

        # optional inputs: read now, so that a wrong file stops the run before any heavy work
        self.model_overrides = read_earth_model(earth_model_file) if earth_model_file else {}
        self.mechanisms = (MechanismTable(read_mechanisms(mechanisms_file), mechanism_tolerance)
                           if mechanisms_file else None)
        # TauP model of the layered earth model: theoretical arrivals when there is no valid pick
        self.local_taup = None
        self._current_outdir = None
        if self.model_overrides:
            try:
                build_dir = tempfile.mkdtemp(prefix="surfquake_taup_")
                self.local_taup, _ = build_local_taup_model(self.model_overrides, build_dir)
            except Exception as error:
                print(f"warning: TauP model not built from {earth_model_file} ({error}): "
                      f"theoretical arrivals will use iasp91")

        if isinstance(source_config, str) and os.path.isfile(source_config):
            self.config_path = source_config
        else:
            raise ValueError(f"source_config {source_config} is not valid. It must be either a "
                             f" valid real_config.ini file or a SourceConfig instance.")

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    def _check_folders(self):

        if bool(self.locations_directory) == bool(self.events_file):
            raise ValueError("Provide exactly one of locations_directory (NLLoc .hyp) or events_file")

        if self.locations_directory and not os.path.isdir(self.locations_directory):
            raise Exception("Loc files directory does not exist")

        if self.events_file and not os.path.isfile(self.events_file):
            raise Exception("Events file does not exist")

        if not os.path.isdir(self.output_directory):
            try:
                os.makedirs(self.output_directory)
            except Exception as error:
                print("An exception occurred:", error)

    def _qml_dir(self):
        qml_dir = os.path.join(self.output_directory, "_events_qml")
        os.makedirs(qml_dir, exist_ok=True)
        return qml_dir

    def _match_mechanism(self, origin_time):
        """(strike, dip, rake) of the focal mechanism of this hypocenter, or None."""
        return None if self.mechanisms is None else self.mechanisms.match(origin_time)

    @staticmethod
    def _add_mechanism(event, mechanism):
        """Add a focal mechanism (strike, dip, rake) to an obspy Event, as its preferred one."""
        strike, dip, rake = mechanism
        fm = FocalMechanism(nodal_planes=NodalPlanes(
            nodal_plane_1=NodalPlane(strike=strike, dip=dip, rake=rake), preferred_plane=1))
        event.focal_mechanisms = [fm]
        event.preferred_focal_mechanism_id = fm.resource_id

    @staticmethod
    def _hyp_picks(hyp_event):
        """NonLinLoc information of every P/S pick of the .hyp:
        {(station, 'P'|'S', pick_key(time)): {'res', 'weight', 'takeoff', 'dist_km'}}

        res: column Res [s]; weight: column Weight (0 = not used by NonLinLoc); takeoff: column RDip
        (0 down, 180 up; None if RQual is 0 or the value is invalid); dist_km: column SDist.
        Keyed by pick, so that every value used belongs to the pick that sets the arrival (a station
        can have several P or S lines: P read on several components, Pg and Pn, ...). The phase is
        the first letter of the NonLinLoc phase (Pg, Pn -> P; Sg, Sn -> S).
        """
        picks = {p.resource_id: p for p in hyp_event.picks}
        info = {}
        for arrival in hyp_event.origins[0].arrivals:
            pick = picks.get(arrival.pick_id)
            phase = (arrival.phase or "").strip().upper()[:1]
            if pick is None or phase not in ("P", "S"):
                continue
            angle = arrival.takeoff_angle
            if angle is not None and not 0.0 <= angle <= 180.0:  # NonLinLoc writes invalid angles as -1
                angle = None
            entry = {
                "res": float(arrival.time_residual) if arrival.time_residual is not None else None,
                "weight": float(arrival.time_weight) if arrival.time_weight is not None else None,
                "takeoff": float(angle) if angle is not None else None,
                "dist_km": degrees2kilometers(arrival.distance) if arrival.distance is not None else None,
            }
            key = (pick.waveform_id.station_code, phase, pick_key(pick.time))
            old = info.get(key)
            # same station, phase and time twice (e.g. two components): keep the line NonLinLoc used
            if old is None or (entry["weight"] or 0.0) > (old["weight"] or 0.0):
                info[key] = entry
        return info

    def scan_folder(self):
        """NonLinLoc .hyp files -> list[EventRecord] (same naming as before)."""
        events, used_qml = [], set()
        for top_dir, _, files in os.walk(self.locations_directory):
            for file in sorted(files):
                # one event per *.hyp; skip NonLinLoc summary files (last.hyp, location.sum.grid0.loc.hyp)
                if (not file.endswith(".hyp") or file.startswith("._") or file == "last.hyp"
                        or ".sum." in file):
                    continue
                file_hyp = os.path.join(top_dir, file)
                try:
                    hyp_event = read_events(file_hyp, format="NLLOC_HYP")[0]
                    o = hyp_event.origins[0]
                except Exception:
                    continue
                parts = file.split(".")
                if len(parts) >= 3:
                    event_id = parts[1] + "_" + parts[2]
                else:
                    event_id = o.time.strftime("%Y%m%d_%H%M%S")

                qml_file, mechanism = file_hyp, self._match_mechanism(o.time)
                if mechanism is not None:
                    # the .hyp (picks included) is rewritten as QuakeML with the mechanism added
                    self._add_mechanism(hyp_event, mechanism)
                    qml_file = os.path.join(self._qml_dir(), f"{event_id}.xml")
                    k = 1
                    while qml_file in used_qml:
                        qml_file = os.path.join(self._qml_dir(), f"{event_id}_{k}.xml")
                        k += 1
                    used_qml.add(qml_file)
                    Catalog(events=[hyp_event]).write(qml_file, format="QUAKEML")

                strike, dip, rake = mechanism if mechanism is not None else (None, None, None)
                events.append(EventRecord(event_id=event_id, evname=file, origin_time=o.time,
                                          latitude=o.latitude, longitude=o.longitude,
                                          depth_km=o.depth * 1E-3, qml_file=qml_file,
                                          strike=strike, dip=dip, rake=rake,
                                          hyp_picks=self._hyp_picks(hyp_event)))
        events.sort(key=lambda e: e.origin_time)
        return events

    def scan_events_file(self):
        """Simple csv/txt (origin_time, lat, lon, depth[km], optional event_id) -> list[EventRecord]."""
        df = pd.read_csv(self.events_file, sep=None, engine="python", comment="#")
        df.columns = [c.strip().lower() for c in df.columns]
        df = df.rename(columns={"latitude": "lat", "longitude": "lon", "depth_km": "depth",
                                "time": "origin_time", "origin": "origin_time",
                                "date_id": "origin_time"})
        missing = {"origin_time", "lat", "lon", "depth"} - set(df.columns)
        if missing:
            raise ValueError(f"Events file lacks columns: {sorted(missing)}")

        qml_dir = self._qml_dir()

        events, used_ids = [], set()
        for _, row in df.iterrows():
            t = UTCDateTime(str(row["origin_time"]).strip())
            if "event_id" in df.columns:
                event_id = str(row["event_id"]).strip()
            else:
                event_id = t.strftime("%Y%m%d_%H%M%S")
            base, k = event_id, 1
            while event_id in used_ids:  # two events in the same second, repeated ids...
                event_id, k = f"{base}_{k}", k + 1
            used_ids.add(event_id)

            lat, lon, depth_km = float(row["lat"]), float(row["lon"]), float(row["depth"])
            origin = Origin(time=t, latitude=lat, longitude=lon, depth=depth_km * 1000.0)  # QuakeML: meters
            ev = Event(origins=[origin], preferred_origin_id=origin.resource_id,
                       resource_id=ResourceIdentifier(f"smi:local/{event_id}"))
            mechanism = self._match_mechanism(t)
            if mechanism is not None:
                self._add_mechanism(ev, mechanism)
            qml_path = os.path.join(qml_dir, f"{event_id}.xml")
            Catalog(events=[ev]).write(qml_path, format="QUAKEML")

            strike, dip, rake = mechanism if mechanism is not None else (None, None, None)
            events.append(EventRecord(event_id=event_id, evname=event_id, origin_time=t,
                                      latitude=lat, longitude=lon, depth_km=depth_km,
                                      qml_file=qml_path, strike=strike, dip=dip, rake=rake))
        return events

    # seconds of data required around the cut window when choosing the files to read
    FILE_MARGIN = 30

    def _cut_window(self, origin_time):
        """(start, end) of the data given to SourceSpec for one event. Single place where it is defined:
        it is used both to choose the files and to cut the traces."""
        dt_noise = 10
        dt_signal = 10 * 60 if self.scale == "regional" else 2700
        return origin_time - dt_noise, origin_time + dt_signal

    def get_event_files(self, ev: EventRecord):
        """Project files whose time span overlaps the cut window of the event.

        Unlike a calendar-day selection, an event close to midnight also gets the file of the
        neighbouring day. Entries without path/stats (left by a filtered search_files) are ignored.
        """
        start, end = self._cut_window(ev.origin_time)
        start, end = start - self.FILE_MARGIN, end + self.FILE_MARGIN
        files = set()
        for entries in self.project.project.values():
            for path, stats in entries:
                if path is None or stats is None:
                    continue
                if stats.starttime <= end and stats.endtime >= start:
                    files.add(path)
        self.files_path = sorted(files)
        return self.files_path

    # ------------------------------------------------------------------
    # SourceSpec call chain
    # ------------------------------------------------------------------
    def _get_config(self, ev: EventRecord):
        return SoursceSpecOptions(config_file=self.config_path, evid=None, evname=ev.evname, hypo_file=None,
                                  outdir=self.output_directory, pick_file=None, qml_file=ev.qml_file,
                                  run_id="", sampleconf=False, station=None,
                                  station_metadata=self.inventory_path, trace_path=self.files_path,
                                  updateconf=None)

    def __cut_signal_wise(self, st, origin_time):
        """Trim every trace to the event window and drop the ones left empty.

        The traces are deliberately NOT merged here. SourceSpec's process_traces receives the pieces
        of each trace id (e.g. the two daily files around midnight), checks gaps and overlaps on them
        (gap_max, overlap_max, "too many gaps in the signal window") and merges them filling gaps with
        zeros. Merging beforehand produced masked arrays whenever there was a gap inside the window,
        and those make SourceSpec's detrend raise NotImplementedError, which loses the whole event.
        """
        start, end = self._cut_window(origin_time)
        st.trim(starttime=start, endtime=end)  # traces completely outside the window are removed
        st = Stream([tr for tr in st if tr.stats.npts > 0])
        self._report_coverage(st, start, end)
        return st

    @staticmethod
    def _report_coverage(st, start, end, min_fraction=0.95, max_lines=8):
        """Print the traces whose data cover little of the window (e.g. neighbouring file not in the project)."""
        window = end - start
        covered = {}
        for tr in st:
            covered[tr.id] = covered.get(tr.id, 0.0) + tr.stats.npts / tr.stats.sampling_rate
        short = sorted((min(c / window, 1.0), tid) for tid, c in covered.items() if c / window < min_fraction)
        for fraction, tid in short[:max_lines]:
            print(f"  warning: {tid}: data cover {100 * fraction:.0f}% of the event window "
                  f"({start} - {end})")
        if len(short) > max_lines:
            print(f"  warning: ... and {len(short) - max_lines} more traces with incomplete data")

    @staticmethod
    def _merged_copy(st):
        """Copy of the stream with one merged (gaps filled with zeros) trace per id."""
        out = Stream()
        for trace_id in sorted({tr.id for tr in st}):
            sel = st.select(id=trace_id).copy()
            try:
                sel.merge(fill_value=0)
            except Exception:  # e.g. different sampling rates: process_traces has already skipped it
                continue
            out += sel
        return out

    def modify_config(self, config):
        for key in config:
            for gui_key in self.gui_mod:
                if key == gui_key:
                    config[key] = self.gui_mod[key]
        return config

    def __run_core_source(self, ev: EventRecord):
        options = self._get_config(ev)

        # Optional inputs: they override the SourceSpec config file for this event
        overrides = dict(self.model_overrides)
        if ev.strike is not None:
            overrides['rp_from_focal_mechanism'] = True

        # Setup stage
        config = configure(options, progname='source_spec', config_overrides=overrides or None)

        if self.gui_mod:
            config = self.modify_config(config)

        setup_logging(config)
        self.rename_list.append([options.outdir, ev.event_id])
        self._current_outdir = options.outdir
        st = read_traces(config)
        # same station code in several networks: give each NonLinLoc pick to one network only
        self._assign_picks_to_networks(st, ev)
        st_trim = self.__cut_signal_wise(st, origin_time=ev.origin_time)

        # Deconvolve, filter, cut traces:
        proc_st = process_traces(config, st_trim)

        # Build spectra (amplitude in magnitude units)
        spec_st, specnoise_st, weight_st = build_spectra(config, proc_st)
        plot_traces(config, proc_st)

        # Spectral inversion
        sspec_output = spectral_inversion(config, spec_st, weight_st)

        # Radiated energy and apparent stress
        radiated_energy_and_apparent_stress(config, spec_st, specnoise_st, sspec_output)

        # Local magnitude
        if config.compute_local_magnitude:
            # local_magnitude takes the first trace of each id, so give it one merged trace per id
            local_magnitude(config, self._merged_copy(st_trim), proc_st, sspec_output)

        # Compute summary statistics from station spectral parameters
        try:
            compute_summary_statistics(config, sspec_output)
        except Exception:
            print("No able to compute statistics")

        # Save output
        write_output(config, sspec_output)
        save_spectra(config, spec_st)

        # Save residuals
        spectral_residuals(config, spec_st, sspec_output)

        # Plotting
        plot_spectra(config, spec_st, specnoise_st, plot_type='regular')
        plot_spectra(config, weight_st, plot_type='weight')
        plot_stacked_spectra(config, spec_st, sspec_output)
        box_plots(config, sspec_output)
        if config.plot_station_map:
            plot_stations(config, sspec_output)

        if config.html_report:
            html_report(config, sspec_output)

        del options
        del config
        del st
        del st_trim
        gc.collect()

    def estimate_source_parameters(self):
        self.events = self.scan_folder() if self.locations_directory else self.scan_events_file()
        self._print_inputs_summary()

        # theoretical arrivals (no valid pick): local layered model if given, else iasp91
        set_local_taup_model(self.local_taup, "local layered model (earth_model_file)")
        for ev in self.events:
            mech = (f" mechanism strike/dip/rake {ev.strike:.1f}/{ev.dip:.1f}/{ev.rake:.1f}"
                    if ev.strike is not None else "")
            print(ev.event_id, ev.origin_time, ev.latitude, ev.longitude, ev.depth_km, mech)

            # Waveform files are chosen per event, from the event's own time window (not per calendar day)
            files = self.get_event_files(ev)
            if not files:
                print("  no waveform file of the project covers this event: skipped")
                continue
            print(f"  {len(files)} waveform files overlap the event window")

            if ev.strike is not None:
                n_rdip = sum(v["takeoff"] is not None for v in (ev.hyp_picks or {}).values())
                source = (f"NonLinLoc hyp (RDip of the pick used, {n_rdip} picks with RDip)"
                          if n_rdip else f"{self._model_name()}")
                print(f"  takeoff angles for the radiation pattern: {source}")
            # NonLinLoc information per pick (Res, Weight, RDip, SDist): only valid for this event
            set_hyp_picks(ev.hyp_picks)
            # SourceSpec plot modules keep per-run globals: start every event clean
            _reset_sourcespec_plot_state()
            self._current_outdir = None
            try:
                self.__run_core_source(ev)
            # SystemExit: sourcespec modules (unmodified) call ssp_exit() -> sys.exit()
            except (Exception, SystemExit) as error:
                print(f"Error estimating source parameters for event {ev.event_id}: "
                      f"{type(error).__name__}: {error}. Please review the log file.")
            finally:
                # table of the picks used, also when the event failed (useful to see why)
                self._write_pick_table(ev)
                clear_hyp_picks()
                # figures left open by a failed event would pile up in memory
                plt.close('all')

        set_local_taup_model(None)
        self.rename_folders()

    def _print_inputs_summary(self):
        print(f"{len(self.events)} events to process")
        if self.model_overrides:
            print(describe_earth_model(self.model_overrides))
        if self.mechanisms is not None:
            n_mech = sum(ev.strike is not None for ev in self.events)
            print(f"Focal mechanisms: {n_mech} of {len(self.events)} events matched "
                  f"(tolerance {self.mechanisms.tolerance:g} s)")
            for line in self.mechanisms.report():
                print("  warning:", line)

    def _model_name(self):
        return "local layered model (earth_model_file)" if self.local_taup is not None else \
            "global model (iasp91 / vp_tt, vs_tt)"

    # columns of the table of picks written per event
    PICK_TABLE_COLUMNS = ["trace_id", "phase", "status", "arrival", "arrival_time", "travel_time_s",
                          "theoretical_time", "model", "nll_res_s", "nll_weight", "takeoff_deg",
                          "takeoff_source", "note", "rejected"]

    def _write_pick_table(self, ev):
        """<outdir>/<event_id>_picks.csv: arrival used per trace and phase (pick or theoretical), the
        NonLinLoc Res/Weight of the pick, the takeoff angle and its source, and the picks rejected."""
        rows = get_pick_log()
        if not rows or not self._current_outdir or not os.path.isdir(self._current_outdir):
            return
        table = pd.DataFrame(rows).reindex(columns=self.PICK_TABLE_COLUMNS)
        table = table.sort_values(["trace_id", "phase"])
        path = os.path.join(self._current_outdir, f"{ev.event_id}_picks.csv")
        table.to_csv(path, index=False, sep=";")
        used = table[table["status"] == "used"]
        skipped = sorted({".".join(tid.split(".")[:2])
                          for tid in table.loc[table["status"] == "skipped", "trace_id"]})
        print(f"  trace arrivals: {int((used['arrival'] == 'pick').sum())} from picks, "
              f"{int((used['arrival'] == 'theoretical').sum())} theoretical"
              + (f"; stations skipped: {', '.join(skipped)}" if skipped else "")
              + f" (details in {os.path.basename(path)})")

    @staticmethod
    def _assign_picks_to_networks(st, ev):
        """Give each NonLinLoc pick to one network when a station code exists in several networks.

        NonLinLoc has no network code and SourceSpec attaches picks by station code only, so every
        network with that station code would get the picks of the other. The pick goes to the network
        whose station distance to the epicentre is closest to the NonLinLoc SDist of that pick
        (networks within 0.5 km of the best one, i.e. co-located, keep it too). Picks without SDist are
        left as they are, with a warning.
        """
        networks = {}
        for tr in st:
            networks.setdefault(tr.stats.station, set()).add(tr.stats.network)
        shared = {sta for sta, nets in networks.items() if len(nets) > 1}
        for sta in sorted(shared):
            if not any(tr.stats.picks for tr in st.select(station=sta)):
                continue  # no picks for this station code (e.g. events file): nothing to assign
            dist = {}
            for tr in st.select(station=sta):
                coords = getattr(tr.stats, "coords", None)
                if coords is not None and tr.stats.network not in dist:
                    d, _, _ = gps2dist_azimuth(ev.latitude, ev.longitude, coords.latitude, coords.longitude)
                    dist[tr.stats.network] = d / 1000.0
            if len(dist) < 2:
                continue
            keep = {}  # id(pick) -> set of networks
            for tr in st.select(station=sta):
                for p in tr.stats.picks:
                    if id(p) in keep:
                        continue
                    info = get_hyp_pick_info(sta, (p.phase or "").upper()[:1], p.time)
                    if info.get("dist_km") is None:
                        print(f"  warning: station code {sta} in networks {sorted(dist)}: pick {p.phase} "
                              f"{p.time} without NonLinLoc distance, kept for all of them")
                        keep[id(p)] = set(dist)
                        continue
                    diff = {net: abs(d - info["dist_km"]) for net, d in dist.items()}
                    best = min(diff.values())
                    keep[id(p)] = {net for net, v in diff.items() if v <= best + 0.5}
            for tr in st.select(station=sta):
                tr.stats.picks = [p for p in tr.stats.picks if tr.stats.network in keep.get(id(p), {tr.stats.network})]
            print(f"  station code {sta} in networks {sorted(dist)}: NonLinLoc picks assigned by distance")

    def rename_folders(self):
        for old_name, event_id in self.rename_list:
            new_name = os.path.join(self.output_directory, event_id)
            try:
                os.rename(old_name, new_name)
            except OSError as error:
                print(f"Couldn't rename {old_name} -> {new_name}: {error}")
