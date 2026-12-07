# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: analysis_events.py
# Program: surfQuake & ISP
# Date: June 2025
# Purpose: Project Manager
# Author: Roberto Cabieces, Thiago C. Junqueira & C. Palacios
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------
import sys
import traceback
import yaml
from obspy import read_inventory, UTCDateTime
from surfquakecore.config.global_config import read_stream
import os
from surfquakecore.data_processing.parser.config_parser import parse_configuration_file
from typing import Optional, List, Union
from surfquakecore.data_processing.seismogram_analysis import SeismogramData, StreamProcessing
from surfquakecore.project.surf_project import SurfProject
from multiprocessing import Pool, cpu_count
from obspy.geodetics import gps2dist_azimuth
from obspy.core.stream import Stream, Trace
from surfquakecore.seismoplot.plot import PlotProj
from collections import defaultdict
import importlib.util
import gc
from surfquakecore.data_processing.test_synth_generator import SyntheticTraceGenerator


class AnalysisEvents:

    def __init__(self, output: Optional[str] = None,
                 inventory_file: Optional[str] = None, config_file: Optional[str] = None,
                 surf_projects: List[SurfProject] = None, plot_config_file: Optional[str] = None,
                 post_script: Optional[str] = None,
                 post_script_stage: Optional[str] = "before", time_segment_start: Optional[str] = None,
                 time_segment_end: Optional[str] = None, reference: Optional[str] = None,
                 phase_list: Optional[list] = None, vel: Optional[float] = None,
                 time_segment: Optional[bool] = False, order_preference: Optional[str] = "trace_first",
                 fast: Union[bool, int] = False):

        self.output = output
        self._exist_folder = False
        self.inventory = None
        self.post_script_func = None
        self.vel = vel
        self.reference = reference
        self.all_traces = []
        self.surf_projects = surf_projects
        self.config_file = config_file

        # Store user-specified time segment (as string or UTCDateTime)
        self.time_segment_start = time_segment_start
        self.time_segment_end = time_segment_end
        self.post_script_stage = post_script_stage
        self.phase_list = phase_list
        self.order_preference = order_preference \
            if order_preference in ("trace_first", "stream_first") else "trace_first"

        if inventory_file:
            try:
                self.inventory = read_inventory(inventory_file)
                print(self.inventory)
            except:
                print("Warning NO VALID inventory file: ", inventory_file)

        self.config = None
        self.source_config = None
        self.df_events = None
        self.time_segment = time_segment

        if self.reference is None:
            self.reference = "event_time"

        if config_file is not None:
            self.config = self.load_analysis_configuration(config_file)
            self.source_config = self.load_source_configuration(config_file)
        if isinstance(fast, int) and not isinstance(fast, bool):
            fast_config = [{'name': 'raw', 'factor': fast, 'integers': True}]
            if config_file is not None:
                self.config = fast_config + self.config
            else:
                self.config = fast_config

        if self.output is not None:
            if not os.path.isdir(self.output):
                try:
                    os.makedirs(self.output, exist_ok=True)
                    print("Output Directory created: ", self.output)
                except OSError as e:
                    print(f"[WARNING] Output directory {self.output} cannot be created ({e}); "
                          f"processed traces will not be written")
                    self.output = None
            else:
                print("Output Directory: ", self.output)

        # Load plotting config
        self.plot_config = None
        if plot_config_file and os.path.exists(plot_config_file):
            try:
                with open(plot_config_file, "r") as f:
                    self.plot_config = yaml.safe_load(f).get("plotting", {})

            except Exception as e:
                print(f"[WARNING] Plot config not loaded: {e}")

        if fast:
            print("Quick and Dirty mode activated")
            self.plot_config = dict(self.plot_config or {})
            self.plot_config["fast"] = True
            self.plot_config["fast_points"] = 1000

        # Load post-processing script
        if post_script:
            self._load_post_script(post_script)

        self._SOURCE_HEADER_KEYS = {"network", "station", "location", "channel",
                                    "sampling_rate", "duration", "starttime"}

    def load_analysis_configuration(self, config_file: str):
        with open(config_file, 'r') as file:
            try:
                yaml_data = yaml.safe_load(file)
                print(f"Loaded: {os.path.basename(file.name)}")
            except Exception as e:
                print(f"Conflictive file at {os.path.basename(file.name)}: {e}")
                return None

        if yaml_data and "Analysis" not in yaml_data and "Source" in yaml_data:
            return []  # generation only, nothing to process

        return parse_configuration_file(yaml_data)

    def load_source_configuration(self, config_file: str):
        with open(config_file, "r") as f:
            yaml_data = yaml.safe_load(f) or {}
        return yaml_data.get("Source")

    def _generate_source_traces(self):
        """Build the input traces from the 'Source' section of the config."""
        if not self.source_config:
            raise ValueError("No 'Source' section found in the config file.")

        stream = Stream()
        for key in sorted(self.source_config, key=lambda k: int(k.split("_")[-1])):
            params = dict(self.source_config[key])
            header = {k: params.pop(k) for k in list(params) if k in self._SOURCE_HEADER_KEYS}
            signal_type = params.pop("signal_type", None)
            if signal_type is None:
                raise ValueError(f"Source '{key}' needs a 'signal_type'.")
            gen = SyntheticTraceGenerator(**header)
            stream.append(gen.generate(signal_type, **params))
        return stream

    def _process_station_traces(self, args):

        file_group, event, model, cut_start, cut_end, inventory, set_header_func = args

        try:
            # Read & merge all files for this station
            st = Stream()
            for trace_path, _ in file_group:
                st += read_stream(trace_path)
            st.merge(method=1, fill_value='interpolate')

            if len(st) == 0:
                return []

            # Extract station info from first trace
            stats = file_group[0][1]
            net, sta = stats.network, stats.station
            origin = event["origin_time"]
            distance_m = baz = az = incidence_angle = -1
            lat = lon = depth = None
            arrivals_info = []

            if self.reference == "event_time":

                lat, lon, depth = event["latitude"], event["longitude"], event["depth"]
                inv_sta = inventory.select(network=net, station=sta)
                sta_coords = inv_sta[0][0].latitude, inv_sta[0][0].longitude, inv_sta[0][0].elevation
                distance_m, baz, az = gps2dist_azimuth(sta_coords[0], sta_coords[1], lat, lon)
                distance_deg = distance_m / 1000 / 111.19

                if self.vel:  # Use velocity-based travel time estimate

                    travel_time = distance_m * 1E-3 / float(self.vel)  # seconds
                    arrival_time = origin + travel_time
                    t1 = arrival_time - cut_start
                    t2 = arrival_time + cut_end
                    st.trim(starttime=t1, endtime=t2)

                else:

                    if self.phase_list:
                        arrivals = model.get_travel_times(source_depth_in_km=depth, distance_in_degree=distance_deg,
                                                          phase_list=self.phase_list)
                    else:
                        arrivals = model.get_travel_times(source_depth_in_km=depth, distance_in_degree=distance_deg)
                    if not arrivals:
                        raise ValueError("No valid arrivals returned by TauPyModel.")

                    for arr in arrivals:
                        arrivals_info.append({
                            "phase": arr.name,
                            "time": (origin + arr.time).timestamp,
                            "ray_param": arr.ray_param_sec_degree,
                            "incident_angle": arr.incident_angle
                        })

                    incidence_angle = arrivals[0].incident_angle
                    first_arrival = origin + arrivals[0].time
                    t1 = first_arrival - cut_start
                    t2 = first_arrival + cut_end
                    st.trim(starttime=t1, endtime=t2)

            else:
                t1 = origin - cut_start
                t2 = origin + cut_end
                st.trim(starttime=t1, endtime=t2)

            if len(st) == 0:
                return []

            traces = []
            for tr in st:
                if self.config and self.order_preference == "trace_first":
                    tr = SeismogramData.run_analysis(tr, self.config, inventory=self.inventory)
                if tr is not None and self.reference == "event_time":
                    tr = set_header_func(tr, distance_km=distance_m / 1000, BAZ=baz, AZ=az,
                                         incidence_angle=incidence_angle, otime=origin.timestamp, lat=lat, lon=lon,
                                         depth=depth, arrivals=arrivals_info)
                traces.append(tr)

            return traces

        except Exception as e:
            print(f"[WARNING] Station group failed: {e}")
            return []

    def _write_files(self, full_stream):
        errors = False
        for j, tr in enumerate(full_stream):
            try:
                t1 = tr.stats.starttime
                base_name = f"{tr.id}.D.{t1.year}.{t1.julday}"
                path_output = os.path.join(self.output, base_name)

                # The H5 writer adds ".h5" to the name, so check for that file.
                # If it exists, append a number: _1, _2, ...
                counter = 1
                while os.path.exists(path_output + ".h5"):
                    path_output = os.path.join(self.output, f"{base_name}_{counter}")
                    counter += 1

                path_output += ".h5"

                print(f"{tr.id} - Writing processed data to {path_output}")
                tr.write(path_output, format="H5")

            except Exception as e:
                errors = True
                print(f"File cannot be written: {self.output}, Error: {e}")

        if errors:
            print("Writing Complete with Errors, check output", self.output)
        else:
            print("Writing Complete, check output", self.output)

    def _set_header(self, tr, distance_km, BAZ, AZ, incidence_angle, otime, lat, lon, depth, arrivals=None):
        tr.stats['geodetic'] = {
            'otime': otime,
            'geodetic': [distance_km, AZ, BAZ, incidence_angle],
            'event': [lat, lon, depth],
            'arrivals': arrivals or []  # ← store arrivals here
        }
        tr.stats.back_azimuth = BAZ
        tr.stats.inclination = incidence_angle
        return tr

    def _cf_both(self):
        """True when the plot shows seismograms and characteristic functions together."""
        return str((self.plot_config or {}).get("cf_mode", "both")).lower() == "both"

    def _clean_traces(self, traces: List[Trace]) -> Stream:
        """
        Filter out empty or invalid Trace objects and return an ObsPy Stream.
        """
        stream = Stream()
        for tr in traces:
            if isinstance(tr, Trace) and len(tr.data) > 0:
                stream.append(tr)
        return stream

    def _headless_plot(self):
        """True when figures are only saved to disk (show_plot: false), so no prompt is needed."""
        return not (self.plot_config or {}).get("show_plot", True)

    def run_waveform_analysis(self, auto: bool = False):

        plot = self._should_plot(auto)
        interactive = False

        if plot and not self._ensure_plot_output_dir(auto):
            return

        if self.surf_projects is None:
            print("No subprojects to process.")
            return

        # Convert string-based time segment (if set) to UTCDateTime
        if hasattr(self, "time_segment_start") and isinstance(self.time_segment_start, str):
            self.time_segment_start = UTCDateTime(self.time_segment_start)
        if hasattr(self, "time_segment_end") and isinstance(self.time_segment_end, str):
            self.time_segment_end = UTCDateTime(self.time_segment_end)

        if isinstance(self.surf_projects, SurfProject):
            self.surf_projects = [self.surf_projects]

        for i, project in enumerate(self.surf_projects):
            while True:
                try:
                    print(f"[INFO] Processing subproject {i} (daily stream)")

                    station_files = defaultdict(list)
                    for trace_list in project.project.values():
                        for trace_path, stats in trace_list:
                            key = f"{stats.network}.{stats.station}"
                            station_files[key].append((trace_path, stats))

                    tasks = []
                    for file_group in station_files.values():
                        tasks.append((
                            file_group,
                            None,  # No event
                            None,  # No model
                            0, 0,  # No cut
                            self.inventory,
                            self._set_header
                        ))

                    if self.post_script_func:
                        results = [self._process_station_analysis(task) for task in tasks]
                    else:
                        with Pool(processes=min(cpu_count(), len(tasks))) as pool:
                            results = pool.map(self._process_station_analysis, tasks)

                    all_traces = [tr for group in results for tr in group if tr is not None]
                    full_stream = self._clean_traces(all_traces)

                    # save memory for further usage
                    del all_traces
                    del results
                    gc.collect()

                    sp = StreamProcessing(full_stream, self.config, self.inventory,
                                          keep_background=self._cf_both())
                    full_stream = sp.run_stream_processing()

                    if self.order_preference == "stream_first":
                        full_stream = self._apply_trace_level_processing(full_stream)

                    print(f"[INFO] Subproject {i}: {len(full_stream)} traces processed")

                    # If post-script is to run BEFORE plotting
                    if self.post_script_func and self.post_script_stage == "before":
                        try:
                            full_stream = self.post_script_func(full_stream, inventory=self.inventory)
                        except Exception as e:
                            print(f"[WARNING] Post-script (before plotting) failed: {e}")

                    # --- Plot if requested ---
                    if full_stream is not None and plot and len(full_stream) > 0:
                        plotter = PlotProj(full_stream, plot_config=self.plot_config, background=sp.background, interactive=interactive,
                                           inventory=self.inventory)
                        full_stream = plotter.plot()

                        for tr in full_stream:
                            if hasattr(tr.stats, "picks"):
                                print(f"Picks found for {tr.id}: {tr.stats.picks}")

                    if self.post_script_func and self.post_script_stage == "after":
                        try:
                            full_stream = self.post_script_func(full_stream, inventory=self.inventory)
                        except Exception as e:
                            print(f"[WARNING] Post-script (after plotting) failed: {e}")

                    # Save output only in auto mode
                    if (auto or self._headless_plot()) and self.output:
                        self._write_files(full_stream)

                    # Prompt only in interactive mode
                    if plot and not self._headless_plot():
                        user_choice = input(
                            f"\n[Prompt] Finished subproject {i}. Type 'c' to continue, "
                            f"'r' to reprocess this event, or 'e' to exit: "
                        ).strip().lower()

                        if user_choice == "c":
                            break
                        elif user_choice == "r":
                            if self.config_file:
                                print(f"[INFO] Reloading config and reprocessing subproject {i}...")
                                self.config = self.load_analysis_configuration(self.config_file)
                            continue
                        elif user_choice == "exit" or user_choice == 'e':
                            print("[INFO] Exiting waveform analysis by user request.")
                            return
                        else:
                            print("[WARN] Unknown command. Assuming 'next'.")
                            break
                    else:
                        break  # automatic mode just continues

                except Exception as e:
                    print(f"[ERROR] Exception in subproject {i}, {e}")
                    traceback.print_exc()
                    print("[INFO] Skipping to next event...")
                    break  # go to next event despite the error

    def run_waveform_cutting(self, cut_start: float, cut_end: float, auto=False):

        from obspy.taup import TauPyModel
        model = TauPyModel("iasp91")

        plot = self._should_plot(auto)
        interactive = False

        if plot and not self._ensure_plot_output_dir(auto):
            return

        if self.surf_projects is None:
            print("No projects to process.")
            return

        for i, project in enumerate(self.surf_projects):
            events = getattr(project, "_events_metadata", [])
            if isinstance(events, dict):
                events = [events]
            if not events:
                print(f"[INFO] Skipping subproject {i}: no associated events")
                continue

            for j, event in enumerate(events):
                while True:
                    try:
                        print(f"[INFO] Cutting traces for subproject {i}, event {j} at {event['origin_time']}")

                        # --- Prepare station-wise file groups ---
                        station_files = defaultdict(list)
                        for trace_list in project.project.values():
                            for trace_path, stats in trace_list:
                                station_key = f"{stats.network}.{stats.station}"
                                station_files[station_key].append((trace_path, stats))

                        # --- Create tasks for each station ---
                        tasks = []
                        for file_group in station_files.values():
                            tasks.append((file_group, event, model, cut_start, cut_end,
                                          self.inventory, self._set_header))

                        # --- Process stations (parallel if no post-script) ---
                        if self.post_script_func:
                            # print("[INFO] Using sequential mode due to post-script")
                            results = [self._process_station_traces(task) for task in tasks]
                        else:
                            with Pool(processes=min(cpu_count(), len(tasks))) as pool:
                                results = pool.map(self._process_station_traces, tasks)

                        # --- Gather and clean traces ---
                        all_traces = [tr for sub in results for tr in sub if tr is not None]
                        full_stream = self._clean_traces(all_traces)

                        del all_traces
                        del results
                        gc.collect()

                        sp = StreamProcessing(full_stream, self.config, self.inventory,
                                          keep_background=self._cf_both())
                        full_stream = sp.run_stream_processing()

                        if self.order_preference == "stream_first":
                            full_stream = self._apply_trace_level_processing(full_stream)

                        print(f"[INFO] Subproject {i}, event {j}: {len(full_stream)} traces kept")

                        # If post-script is to run BEFORE plotting
                        if self.post_script_func and self.post_script_stage == "before":
                            try:
                                full_stream = self.post_script_func(full_stream, inventory=self.inventory,
                                                                    event=event)
                            except Exception as e:
                                print(f"[WARNING] Post-script (before plotting) failed: {e}")

                        # --- Plot if requested ---
                        if full_stream is not None and plot and len(full_stream) > 0:
                            plotter = PlotProj(full_stream, plot_config=self.plot_config, background=sp.background, interactive=interactive,
                                               inventory=self.inventory)
                            try:
                                full_stream = plotter.plot()
                            except Exception as e:
                                print(f"[ERROR] Plotting failed: {e}")


                        # --- Post-script (optional) --- # Might be user has edited the header of full_stream traces
                        if self.post_script_func and self.post_script_stage == "after":
                            try:
                                full_stream = self.post_script_func(full_stream, inventory=self.inventory,
                                                                    event=event)
                            except Exception as e:
                                print(f"[WARNING] Post-script (after plotting) failed: {e}")

                        # --- Save output if requested ---
                        if (auto or self._headless_plot()) and self.output:
                            self._write_files(full_stream)

                        # --- User prompt for next action ---
                        if plot and not self._headless_plot():
                            user_choice = input(
                                f"\n[Prompt] Finished subproject {i}, event {j}. Type 'c' to continue, "
                                f"'r' to reprocess this event, or 'e' to exit: "
                            ).strip().lower()

                            if user_choice == "c":
                                break  # Exit the while-loop → go to next event

                            elif user_choice == "r":
                                if self.config:
                                    print(
                                        f"[INFO] Loading parametrization and Reprocessing subproject {i}, event {j}...")
                                    self.config = self.load_analysis_configuration(self.config_file)
                                continue  # Rerun same event

                            elif user_choice == "exit" or user_choice == "e":
                                print("[INFO] Exiting waveform cutting by user request.")
                                return  # Exit entire `run_waveform_cutting`

                            else:
                                print("[WARN] Unknown command. Assuming 'next'.")
                                break
                        else:
                            break  # No prompt: go to next event

                    except Exception as e:
                        print(f"[ERROR] Exception in subproject {i}, event {j}: {e}")
                        traceback.print_exc()
                        print("[INFO] Skipping to next event...")
                        break  # go to next event despite the error

    def run_fast_waveform_analysis(self, data_files, auto: bool = True, merge: bool = False, generate: bool = False):

        """
        Lightweight waveform analysis for raw file-based input using self.data_files.
        Skips event/model logic, cuts, and segment filters.
        """

        plot = self._should_plot(auto)
        interactive = False

        if plot and not self._ensure_plot_output_dir(auto):
            return

        if merge:
            self.time_segment = True

        # Convert string-based time segment (if set) to UTCDateTime
        if hasattr(self, "time_segment_start") and isinstance(self.time_segment_start, str):
            self.time_segment_start = UTCDateTime(self.time_segment_start)
        if hasattr(self, "time_segment_end") and isinstance(self.time_segment_end, str):
            self.time_segment_end = UTCDateTime(self.time_segment_end)

        station_files = defaultdict(list)

        # 0. Scanning traces

        for file_path in data_files:
            try:
                st = read_stream(file_path, headonly=True)

                for tr in st:
                    key = f"{tr.stats.network}.{tr.stats.station}"
                    station_files[key].append((file_path, tr.stats))
            except Exception as e:
                print(f"[WARNING] Failed to read file {file_path}: {e}")
                continue

        tasks = [(file_group, None, None, 0, 0, self.inventory, self._set_header)
                 for file_group in station_files.values()]

        try:
            while True:

                # 1. Station processing — always runs, serial only if post_script_func exists (pickle constraint)
                # 1. Station processing, or synthetic generation when no -w was given
                if generate:
                    raw = Stream([self._set_header(tr, distance_km=-1, BAZ=-1, AZ=-1, incidence_angle=-1,
                                                   otime=None, lat=None, lon=None, depth=None)
                                  for tr in self._generate_source_traces()])
                    if self.order_preference == "trace_first":
                        raw = self._apply_trace_level_processing(raw)
                    results = [list(raw)]
                elif self.post_script_func:
                    results = [self._process_station_analysis(task) for task in tasks]
                else:
                    with Pool(processes=min(cpu_count(), len(tasks))) as pool:
                        results = pool.map(self._process_station_analysis, tasks)

                # 2. Clean & assemble stream — always runs
                all_traces = [tr for group in results for tr in group if tr is not None]
                full_stream = self._clean_traces(all_traces)
                del all_traces, results
                gc.collect()

                # 3. Trace-level and stream-level processing — order depends on user preference
                sp = StreamProcessing(full_stream, self.config, self.inventory,
                                          keep_background=self._cf_both())
                full_stream = sp.run_stream_processing()

                if self.order_preference == "stream_first":
                    full_stream = self._apply_trace_level_processing(full_stream)

                print(f"[INFO] Fast mode: {len(full_stream)} traces processed")

                # 4. Post-script BEFORE plotting — user injection point (trace or stream level)
                if self.post_script_func and self.post_script_stage == "before":
                    try:
                        full_stream = self.post_script_func(full_stream, inventory=self.inventory)
                    except Exception as e:
                        print(f"[WARNING] Post-script (before plotting) failed: {e}")

                # 5. Plot — optional
                if full_stream and plot:
                    plotter = PlotProj(full_stream, plot_config=self.plot_config, background=sp.background, inventory=self.inventory,
                                       interactive=interactive, data_files=data_files)
                    full_stream = plotter.plot()

                # 6. Post-script AFTER plotting — user injection point (trace or stream level)
                if self.post_script_func and self.post_script_stage == "after":
                    try:
                        full_stream = self.post_script_func(full_stream, inventory=self.inventory)
                    except Exception as e:
                        print(f"[WARNING] Post-script (after plotting) failed: {e}")

                if (auto or self._headless_plot()) and self.output:
                    self._write_files(full_stream)

                # --- User prompt for next action ---
                if plot and not self._headless_plot():
                    user_choice = input(
                        f"\n[Prompt] Finished processing. Type 'c' to continue, "
                        f"'r' to reprocess this event, or 'e' to exit: "
                    ).strip().lower()

                    if user_choice == "c":
                        break  # Exit the while-loop → go to next event

                    elif user_choice == "r":
                        if self.config_file:
                            print(f"[INFO] Loading parametrization and Reprocessing...")
                            self.config = self.load_analysis_configuration(self.config_file)
                            self.source_config = self.load_source_configuration(self.config_file)
                        continue  # Rerun same event

                    elif user_choice == "exit" or user_choice == "e":
                        print("[INFO] Exiting waveform cutting by user request.")
                        return  # Exit entire `run_waveform_cutting`

                    else:
                        print("[WARN] Unknown command. Assuming 'next'.")
                        break
                else:
                    break  # No prompt: go to next event

        except Exception as e:
            print(f"[ERROR] Exception during fast waveform analysis: {e}")
            import traceback
            traceback.print_exc()

    def _process_station_analysis(self, args):

        file_group, _, _, _, _, inventory, set_header_func = args
        try:
            st = Stream()
            for trace_path, _ in file_group:
                st += read_stream(trace_path)

            # TODO: This line is very important, default behaviour is not merging traces /
            #  in processing_daily when time_segment automatically merge the stream

            if self.time_segment:
                st.merge(method=1, fill_value='interpolate')

            # Trim to time segment if defined
            if hasattr(self, "time_segment_start") and hasattr(self, "time_segment_end"):
                st.trim(starttime=self.time_segment_start, endtime=self.time_segment_end)

            if len(st) == 0:
                return []

            # stats = file_group[0][1]
            # net, sta = stats.network, stats.station

            traces = []
            for tr in st:
                if self.config and self.order_preference == "trace_first":
                    tr = SeismogramData.run_analysis(tr, self.config, inventory=self.inventory)
                if tr is None:
                    continue
                if 'geodetic' in tr.stats:
                    pass
                else:
                    tr = set_header_func(tr, distance_km=-1, BAZ=-1, AZ=-1, incidence_angle=-1,
                                         otime=None, lat=None, lon=None, depth=None)
                traces.append(tr)

            return traces

        except Exception as e:
            print(f"[WARNING] Failed station processing: {e}")
            return []

    def _apply_trace_level_processing(self, stream):
        """
        Apply all trace-level steps from self.config to every trace in `stream`,
        in the order they appear in the config. Stream-level steps (handled by
        StreamProcessing) are silently ignored by SeismogramData.run_analysis,
        so this is safe to call with the full shared config list.
        """
        if not self.config:
            return stream

        processed = []
        for tr in stream:
            tid = tr.id
            tr = SeismogramData.run_analysis(tr, self.config, inventory=self.inventory)
            if tr is None:
                print(f"[WARNING] Trace-level processing failed for {tid}; trace dropped.")
                continue

            processed.append(tr)

        return self._clean_traces(processed)

    def _load_post_script(self, script_path: str):
        if not os.path.exists(script_path):
            print(f"[WARNING] Post-script file not found: {script_path}")
            return

        try:
            spec = importlib.util.spec_from_file_location("post_module", script_path)
            post_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(post_module)

            if hasattr(post_module, "run") and callable(post_module.run):
                self.post_script_func = post_module.run
                print(f"[INFO] Post-script loaded successfully from: {script_path}")
            else:
                print(f"[WARNING] Script {script_path} must define a callable `run(stream, inventory, event=None)`")
        except Exception as e:
            print(f"[ERROR] Failed to import post-script {script_path}: {e}")

    def _ensure_plot_output_dir(self, auto=False):
        """
        Check (and if needed create) the figure output folder BEFORE processing.

        Parameters
        ----------
        auto : bool
            True when running with -a / --auto. In that case the method never
            asks anything: a missing folder is created automatically.

        Returns
        -------
        bool
            True  -> the folder is ready (or figures are not being saved), keep going.
            False -> the process must stop (user declined or folder could not be created).
        """
        out_dir = (self.plot_config or {}).get("plot_output_path")
        if not out_dir:
            return True  # figures are not being saved, nothing to check

        out_dir = os.path.abspath(os.path.expanduser(out_dir))
        if os.path.isdir(out_dir):
            return True

        # Ask only if a person can answer: not in -a mode and with a real terminal
        can_ask = (not auto) and sys.stdin.isatty()

        if can_ask:
            answer = input(f"[WARN] Plot output folder does not exist:\n  {out_dir}\n"
                           f"Create it and continue? [y/N]: ").strip().lower()
            if answer not in ("y", "yes", "s", "si", "sí"):
                print("[INFO] Process aborted: output folder was not created.")
                return False
        else:
            # -a mode, cron, pipe, script: nobody can answer, never hang
            print(f"[INFO] Plot output folder does not exist, creating it: {out_dir}")

        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            print(f"[ERROR] Could not create {out_dir}: {e}")
            return False

        return True

    def _saves_plots(self):
        cfg = self.plot_config or {}
        return (not cfg.get("show_plot", True)) and bool(cfg.get("plot_output_path"))

    def _should_plot(self, auto):
        if self._saves_plots():
            return True
        if auto:
            return False
        if self._headless_plot():
            print("[WARN] show_plot is false and plot_output_path is not set: "
                  "nothing to display or save, plotting skipped.")
            return False
        return True