# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: main.py
# Program: surfQuake CLI runner
# Date: June 2026
# Purpose: Command Line Interface Core
# Author: Roberto Cabieces & Thiago C. Junqueira
# Email: rcabdia@roa.es // Roberto.Cabieces@cmre.nato.int
# --------------------------------------------------------------------

import warnings
import os

from surfquakecore.spectral.specrun import TraceCrossSpectralResult

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
import sys
import traceback
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from dataclasses import dataclass
from multiprocessing import freeze_support
from typing import Optional

# should be equal to [project.scripts]
__entry_point_name = "surfquake"
web_tutorial_address = "https://projectisp.github.io/surfquaketutorial.github.io/"


@dataclass
class _CliActions:
    name: str
    run: callable
    description: str = ""
    hidden: bool = False  # hidden commands work but are not listed in help


# Add this helper somewhere near main() (e.g., above main)
def resolve_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(os.getcwd(), path))


def make_abs(path: Optional[str]) -> Optional[str]:
    return os.path.abspath(path) if path else None


def parse_datetime(dt_str: str):
    # try with microseconds, fall back if not present
    from datetime import datetime

    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            continue
    raise ValueError(f"Date string not in expected format: {dt_str}")


def _create_actions():
    _actions = {
        "project": _CliActions(
            name="project", run=_project,
            description="Create a project by indexing waveform files."
        ),
        "pick": _CliActions(
            name="pick", run=_pick,
            description="Run PhaseNet to pick P/S wave arrivals."
        ),
        "ccpick": _CliActions(
            name="ccpick", run=_ccpick,
            description="Cross-correlation (template matching) picker, PhaseNet-compatible output."
        ),
        "associate": _CliActions(
            name="associate", run=_associate,
            description="Associate picks into events using REAL."
        ),
        "trigg": _CliActions(
            name="trigg", run=_trigg,
            description="Detect events in continuous data (coincidence trigger STA/LTA or Kurtosis)."
        ),
        "ellipticity": _CliActions(
            name="ellipticity", run=_ellipticity,
            description="Rayleigh-wave ellipticity (H/V) with DOP-E (degree of polarization)."
        ),
        "ellipplot": _CliActions(
            name="ellipplot", run=_ellipplot,
            description="Plot / re-filter saved ellipticity results (.ellip files)."
        ),
        "locate": _CliActions(
            name="locate", run=_locate,
            description="Locate events using NonLinLoc."
        ),
        "source": _CliActions(
            name="source", run=_source,
            description="Estimate source parameters from spectra."
        ),
        "polarity": _CliActions(
            name="polarity", run=_polarity,
            description="Determine automatically first-motion polarities."
        ),
        "focmec": _CliActions(
            name="focmec", run=_focmec,
            description="Compute focal mechanisms from polarities (FOCMEC)."
        ),
        "plotmec": _CliActions(
            name="plotmec", run=_plotmec,
            description="Plot focal mechanism beachballs and polarities."
        ),
        "mti": _CliActions(
            name="mti", run=_mti,
            description="Moment tensor inversion (Bayesian ISOLA)."
        ),
        "csv2xml": _CliActions(
            name="csv2xml", run=_csv2xml,
            description="Convert station CSV and RESP files to StationXML."
        ),
        "buildcatalog": _CliActions(
            name="buildcatalog", run=_buildcatalog,
            description="Build a catalog combining SurfQuake outputs."
        ),
        "plotmap": _CliActions(
            name="plotmap", run=_plotmap,
            description="Seismicity map of a QuakeML catalog."
        ),
        "cat_stats": _CliActions(
            name="cat_stats", run=_cat_stats,
            description="Time evolution of a catalog: rate, magnitude, depth, b-value (and video)."
        ),
        "buildmticonfig": _CliActions(
            name="buildmticonfig", run=_buildmticonfig,
            description="Generate MTI config files from a catalog + template."
        ),
        "processing": _CliActions(
            name="processing", run=_processing,
            description="Process/cut event waveforms."
        ),
        "processing_daily": _CliActions(
            name="processing_daily", run=_processing_daily,
            description="Process continuous data in daily/time segments."
        ),
        "quick": _CliActions(
            name="quick", run=_quickproc,
            description="Quick processing directly from waveform files."
        ),
        "specplot": _CliActions(
            name="specplot", run=_specplot,
            description="Plot saved spectrum/spectrogram/CWT results."
        ),
        "beamplot": _CliActions(
            name="beamplot", run=_beamplot,
            description="Plot saved beamforming results and detect peaks."
        ),
        "info": _CliActions(
            name="info", run=_info,
            description="Print waveform header information."
        ),
        "explore": _CliActions(
            name="explore", run=_explore,
            description="Plot data availability."
        ),
        "ppsdDB": _CliActions(
            name="ppsdDB", run=_ppsdDB,
            description="Create DB of Probability Power Density Functions (PPSD)"),

        "ppsdPlot": _CliActions(
            name="ppsdPlot", run=_ppsdPlot,
            description="Plotting tool for PPSD DB"),

        "ant_create_dict": _CliActions(
            name="ant_create_dict", run=_ant_create_dict,
            description="Create ANT Project"),

        "ant_process_matrix": _CliActions(
            name="ant_process_matrix", run=_ant_process_matrix,
            description="Create Frequency Domain Noise matrix"),

        "ant_cross_stack": _CliActions(
            name="ant_cross_stack", run=_ant_cross_stack,
            description="Cross Correlate and Stack Noise matrix"),

        "ant_clock": _CliActions(
            name="ant_clock", run=_ant_clock,
            description="Clock-drift polynomials (BIC) from ANT daily stacks"),

        "rf_cut": _CliActions(
            name="rf_cut", run=_rf_cut,
            description="Cut teleseismic event windows for receiver functions"),

        "rf_compute": _CliActions(
            name="rf_compute", run=_rf_compute,
            description="Compute receiver functions (deconvolution + QC)"),

        "rf_plot": _CliActions(
            name="rf_plot", run=_rf_plot,
            description="Receiver-function record sections and stacks"),

        "rf_hk": _CliActions(
            name="rf_hk", run=_rf_hk,
            description="H-k stacking (crustal thickness and Vp/Vs)"),

        "rf_map": _CliActions(
            name="rf_map", run=_rf_map,
            description="Global map of events and stations (azimuthal equidistant)"),

        "rf_ccp": _CliActions(
            name="rf_ccp", run=_rf_ccp,
            description="Common conversion point stacking and cross-sections"),

        "cwt_aftan": _CliActions(
            name="cwt_aftan", run=_cwt_aftan,
            description="Automatic Frequency-Time Analysis of group and "
                        "phase velocity dispersion from EGFs or Earthquakes"),

        "hspec96": _CliActions(
            name="hspec96", run=_hspec96,
            description="Green's functions by frequency-wavenumber integration (CPS hprep96 + hspec96)"),

        "hpulse96": _CliActions(
            name="hpulse96", run=_hpulse96,
            description="Convolve Green's functions with a source time function (CPS hpulse96)"),

        "synthetics": _CliActions(
            name="synthetics", run=_synthetics,
            description="Synthetic seismograms from Green's functions: DC, MT, explosion, force (fmech96)"),

        "surfdisp": _CliActions(
            name="surfdisp", run=_surfdisp,
            description="Rayleigh / Love dispersion curves (phase + group velocity) of a CPS model96"),

        "make_config": _CliActions(name="make_config", run=_make_config,
                                   description="Generate Sample Config files"),

        "config": _CliActions(
            name="config", run=_config,
            description="Show/set global SurfQuake defaults "
                        "(e.g. waveform read format, check_compression)."),

        # Easter egg: deliberately not listed in `surfquake -h`.
        "play": _CliActions(
            name="play", run=_play, hidden=True,
            description="Take a break."),
    }

    return _actions


def _print_main_help(actions: dict):
    print("Avilable Commands:\n")

    width = max((len(k) for k in actions.keys()), default=0)
    groups = _command_groups()
    already_printed = set()

    for group_name, command_names in groups.items():
        print(f"{group_name}:")
        for name in command_names:
            action = actions.get(name)
            if action is None:
                continue

            desc = (action.description or "").strip()
            print(f"  {name:<{width}}  {desc}")
            already_printed.add(name)

        print()

    remaining = [
        name for name, action in actions.items()
        if name not in already_printed and not action.hidden
    ]

    if remaining:
        print("Other:")
        for name in remaining:
            action = actions[name]
            desc = (action.description or "").strip()
            print(f"  {name:<{width}}  {desc}")
        print()

    print(f"Usage: {__entry_point_name} <command> [options]")
    print(f"Usage: {__entry_point_name} <command> -h command-specific help, for example >> surfquake project -h\n")


def _command_groups():
    return {
        "Section 1: Project / Metadata / Catalog": [
            "project", "make_config", "config", "csv2xml", "buildcatalog", "buildmticonfig", "plotmap", "cat_stats"
        ],
        "Section 2: Waveform Processing / Inspection": ["quick", "info", "explore",
                                                        "processing", "processing_daily",
                                                        ],
        "Section 3: Detection  /  Picking / Association": [
            "pick", "ccpick", "associate", "trigg",
        ],
        "Section 4: Location / Source / Mechanism": [
            "locate", "source", "polarity", "focmec", "plotmec", "mti",
        ],

        "Section 5: Time-Frequency  /  Array processing Plotting": [
            "specplot", "beamplot",
        ],
        "Section 6: PPSD / Ambient Noise": [
            "ppsdDB", "ppsdPlot", "ant_create_dict",
            "ant_process_matrix", "ant_cross_stack", "ant_clock", "cwt_aftan", "ellipticity", "ellipplot",
        ],
        "Section 7: Receiver Functions": [
            "rf_cut", "rf_compute", "rf_plot", "rf_hk", "rf_ccp", "rf_map",
        ],
        "Section 8: Synthetic Seismograms (optional: pip install surfquake[synth])": [
            "hspec96", "hpulse96", "synthetics",
        ],
        "Section 9: Surface-Wave Dispersion": [
            "surfdisp",
        ],
    }


def main():
    actions = _create_actions()

    try:
        input_action = sys.argv[1]
    except IndexError:
        # No arguments → show help and exit cleanly
        _print_main_help(actions)
        sys.exit(0)

    # Remove the command from argv so subcommands work as before
    sys.argv.pop(1)

    if input_action in ("-h", "--help", "help"):
        _print_main_help(actions)
        sys.exit(0)

    if action := actions.get(input_action, None):
        action.run()
        sys.exit(0)
    else:
        print(f"[ERROR] Unknown command: {input_action}\n")
        _print_main_help(actions)
        sys.exit(1)


def _play():
    """Hidden easter egg: surfquake play [--level 0-5] [--speed 0-100]."""
    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} play",
        description="BOMBER (Amstrad CPC, 1984). Flatten the city before you land.",
    )
    arg_parse.add_argument("--level", type=int, default=3,
                           help="0 = tallest buildings (hardest), 5 = easiest")
    arg_parse.add_argument("--speed", type=int, default=30,
                           help="0 = fastest, 100 = slowest")
    args = arg_parse.parse_args()

    try:
        from surfquakecore.easter_egg.bomber import run
    except ImportError as exc:
        print(f"BOMBER needs PyQt5 ({exc}).")
        sys.exit(1)
    sys.exit(run(level=args.level, speed=args.speed))


def _config():
    """
    Command-line interface to view and edit the global SurfQuake configuration (INI file).
    """
    from surfquakecore.config.global_config import (
        OPTIONS, get_config, set_value, reset_value, format_value,
        user_config_path, project_config_path,
    )

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} config",
        description="View and edit global SurfQuake defaults",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
            Global defaults used by all SurfQuake tools, stored in an INI file.
            Precedence (highest first): explicit argument > environment variable >
            project file (./surfquake.ini) > user file > built-in default.

        Actions:
            show                    Print the effective values and where each one comes from
            get   KEY               Print the effective value of one key
            set   KEY VALUE         Save a value (user file; use --project for ./surfquake.ini)
            reset [KEY]             Remove KEY (or the whole file) from the user/project file
            path                    Print the config file locations

        Available keys:
{keys}

        Usage Examples:
            surfquake config show
            surfquake config set read.format MSEED
            surfquake config set read.format auto
            surfquake config set read.check_compression false
            surfquake config set read.check_compression false --project
            surfquake config reset read.format
            surfquake config reset            (removes the whole user file)

        Notes:
            'auto' (also none/null) stores None, which lets ObsPy guess the file format.
            The user file location can be redirected with the SURFQUAKE_CONFIG environment
            variable. Any key can be overridden for one session with an environment variable,
            e.g. SURFQUAKE_READ_FORMAT=SAC.
        """.replace("{keys}", "\n".join(f"            {k:<26}{o.help}" for k, o in OPTIONS.items())),
    )
    sub = arg_parse.add_subparsers(dest="action", metavar="<action>")

    sub.add_parser("show", help="Print effective values and their source")

    p_get = sub.add_parser("get", help="Print the effective value of a key")
    p_get.add_argument("key", type=str)

    p_set = sub.add_parser("set", help="Save a value")
    p_set.add_argument("key", type=str)
    p_set.add_argument("value", type=str)
    p_set.add_argument("--project", action="store_true",
                       help="Write to ./surfquake.ini instead of the user file")

    p_reset = sub.add_parser("reset", help="Remove a key (or the whole file)")
    p_reset.add_argument("key", type=str, nargs="?", default=None)
    p_reset.add_argument("--project", action="store_true",
                         help="Act on ./surfquake.ini instead of the user file")

    sub.add_parser("path", help="Print the config file locations")

    parsed = arg_parse.parse_args()

    if parsed.action is None:
        arg_parse.print_help()
        return

    if parsed.action == "show":
        cfg = get_config(reload=True)
        user_p, proj_p = user_config_path(), project_config_path()
        print("SurfQuake configuration")
        print(f"  user file    : {user_p}{'' if user_p.is_file() else '  (not found)'}")
        print(f"  project file : {proj_p}{'' if proj_p.is_file() else '  (not found)'}\n")
        width = max(len(k) for k in OPTIONS)
        print(f"  {'key':<{width}}  {'value':<8}  source")
        for key, value, source in cfg.items():
            print(f"  {key:<{width}}  {format_value(value):<8}  {source}")
        return

    try:
        if parsed.action == "get":
            print(format_value(get_config(reload=True).get(parsed.key)))

        elif parsed.action == "set":
            path, value = set_value(parsed.key, parsed.value,
                                    scope="project" if parsed.project else "user")
            print(f"[config] {parsed.key.lower()} = {format_value(value)}   ({path})")

        elif parsed.action == "reset":
            path = reset_value(parsed.key, scope="project" if parsed.project else "user")
            if path is None:
                print("[config] Nothing to reset.")
            else:
                what = parsed.key.lower() if parsed.key else "all keys"
                print(f"[config] Reset {what}   ({path})")

        elif parsed.action == "path":
            print(f"user    : {user_config_path()}")
            print(f"project : {project_config_path()}")

    except (KeyError, ValueError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"[ERROR] {msg}")
        sys.exit(1)


def _make_config():
    """
    Command-line interface for create sample config files
    """
    from surfquakecore import SAMPLE_CONFIGS
    import shutil
    from pathlib import Path

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} make_config",
        description="Make a sample config file",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
            This command generate different types of config files to be used in surfquake tools.

        Key Arguments:
            -c, --config_type    [REQUIRED]         Config type 
            -o, --output_folder  [REQUIRED]         Output_folder for saving configuration

        Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/

        List of available configuration templates
        ----------------------------------------------------------------------------------------
        1. Configurations to be used with commands: quick, processing and processing_daily.

        typical_config   ->  Slim template for basic signal processing
        config_all       ->  Template containing all available seismic processing
        stream_config    ->  Template containing processing steps dedicated for a stream of traces
        spectral_config  ->  Template for generate spectrum, spectrogram and continuous wavelet transform
        ch_functions     ->  Characteristic functions (Kurtosis, SNRs... and so on)
        plotting_config  ->  Template for plotting
        test_sign_config ->  Template for generate test synthetic signals
        events           ->  Event file template

        ----------------------------------------------------------------------------------------
        2. Configurations of script inputs

        script_template  ->  Template containing a python template script to perform your own code
        script_air_X     ->  Template containing a python template script to plugg your own code when 
                             plot seismogram (X is num (1-3) of script example)

        ----------------------------------------------------------------------------------------
        3. Configurations to be used with commands: associate, locate and mti.

        real_config      -> Template to associate picks
        coin_config      -> Template for Coincidence Trigger
        ellip_config     -> Template for Rayleigh-wave ellipticity (DOP-E)
        map_config       -> Template for the seismicity map (plotmap)
        stats_config     -> Template for the time evolution of the seismicity (cat_stats)
        nll_config       -> Template for locate events
        sspec_config     -> Template for source parameters estimation (SourceSpec: Mw, Ml, Q...)
        mti_config       -> Template for Moment Tensor Inversion
        ----------------------------------------------------------------------------------------

        Usage Example:
            > surfquake make_config -c stream_config -o ./configs
            > surfquake make_config -c script_air_1 -o ./configs
        """
    )
    available_configs = ["typical_config", "config_all", "stream_config", "spectral_config", "events",
                         "plotting_config", "script_template", "coin_config", "real_config", "nll_config", "mti_config",
                         "ch_functions", "script_air_1", "script_air_2", "script_air_3", "test_sign_config",
                         "sspec_config", "ellip_config", "map_config", "stats_config"]

    arg_parse.add_argument("-c", "--config_type", help="Config type name", type=str, required=True)

    arg_parse.add_argument("-o", "--output_folder", help="Output folder to be saved the configuration",
                           type=str, required=True)
    parsed_args = arg_parse.parse_args()
    print(parsed_args)
    output_folder = make_abs(parsed_args.output_folder)
    input_folder = Path(SAMPLE_CONFIGS)

    if parsed_args.config_type in available_configs:
        for file in input_folder.iterdir():
            if file.is_file() and file.stem == parsed_args.config_type:
                print(file.name)
                input = os.path.join(SAMPLE_CONFIGS, file.name)
                print("Input path", input)
                print("Output folder", output_folder)
                shutil.copy2(input, output_folder)
                break
    else:
        print("Configuration type doesn't match any available config, please review the available config types")


def _project():
    """
    Command-line interface for creating a seismic project.
    """
    from surfquakecore.project.surf_project import SurfProject
    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} project",
        description="Create a seismic project by indexing seismogram files and storing their metadata.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        This command creates a seismic project — a file-based database that stores paths
        to waveform files and their associated metadata. Projects simplify later processing.

    Usage Example:
        > surfquake project -d ./data_directory -s ./projects -n my_project -v

    Key Arguments:
        -d, --data           [REQUIRED]         Path to waveform data directory (or file pattern)
        -s, --save_path      [REQUIRED]         Directory to save the project file
        -n, --name           [REQUIRED]         Name of the project (e.g., "my_experiment")
        -v, --verbose        [OPTIONAL]         Print detailed file discovery and indexing logs

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
    """
    )

    arg_parse.add_argument("-d", "--data_dir", help="Path to data files directory", type=str, required=True)

    arg_parse.add_argument("-s", "--save_dir", help="Path to directory where project will be saved", type=str,
                           required=True)

    arg_parse.add_argument("-n", "--project_name", help="Project Name", type=str, required=True)

    arg_parse.add_argument("-v", "--verbose", help="information of files included on the project",
                           action="store_true")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    print(f"Project from {parsed_args.data_dir} saving to {parsed_args.save_dir} as {parsed_args.project_name}")
    sp = SurfProject(make_abs(parsed_args.data_dir))
    project_file_path = os.path.join(make_abs(parsed_args.save_dir), parsed_args.project_name)
    sp.search_files(verbose=parsed_args.verbose)
    print(sp)
    sp.save_project(path_file_to_storage=project_file_path)


def _pick():
    from surfquakecore.phasenet.phasenet_handler import PhasenetISP, PhasenetUtils
    from surfquakecore.project.surf_project import SurfProject
    from dateutil import parser
    import time

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} pick",
        description="Use PhaseNet deep learning model to pick P- and S-wave arrivals.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        This command applies the PhaseNet deep neural network to estimate the arrival times
        of P- and S-waves in local and regional seismic events.

        Picks are automatically generated from your project traces and saved to the specified directory.

    Usage Example:
        > surfquake pick -f ./my_project.json -d ./picks_output -p 0.3 -s 0.3 --verbose

    Key Arguments:
        -f, --project_file        [REQUIRED]    Path to your seismic project file
        -o, --output_dir          [REQUIRED]    Directory to save pick results
        -pt, --p_thresh           [OPTIONAL]    Threshold for P-wave probability (0–1) (default: 0.3)
        -st, --s_thresh           [OPTIONAL]    Threshold for S-wave probability (0–1) (default: 0.3)
        -n,  --net                [OPTIONAL]    Network code filter (default: *)
        -s,  --station            [OPTIONAL]    Station code filter (default: *, e.g. SFS|ARNO)
        -ch, --channel            [OPTIONAL]    Channel filter (default: *, e.g. BH?)
             --min_date           [OPTIONAL]    Filter Start date (format: YYYY-MM-DD HH:MM:SS), DEFAULT min date of the project
             --max_date           [OPTIONAL]    Filter End date   (format: YYYY-MM-DD HH:MM:SS), DEFAULT max date of the project
             --device            [OPTIONAL]    Choices [auto|cpu|gpu], (default auto)
        -v, --verbose             [OPTIONAL]    Enable detailed logging

    Reference:
        Zhu & Beroza (2019). PhaseNet: A Deep-Neural-Network-Based Seismic Arrival-Time Picking Method,
        Geophysical Journal International.

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
    """
    )

    arg_parse.usage = ("Run picker: -f [path to your project file] "
                       "-d [path to your pick saving directory] "
                       "-p [P-wave threshold] -s [S-wave threshold] --device auto --verbose")

    arg_parse.add_argument("-f", "--project_file", help="Path to your project file",
                           type=str, required=True)
    arg_parse.add_argument("-o", "--output_dir",
                           help="Path to directory where picks will be saved", type=str, required=True)
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)
    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)
    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)
    arg_parse.add_argument("-pt", "--p_thresh", help="P-wave threshold", type=float, default=0.3)
    arg_parse.add_argument("-st", "--s_thresh", help="S-wave threshold", type=float, default=0.3)
    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)
    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)
    arg_parse.add_argument("-v", "--verbose", help="Show detailed log output", action="store_true")
    arg_parse.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto", help="Device for PhaseNet")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    sp_loaded = SurfProject.load_project(path_to_project_file=make_abs(parsed_args.project_file))

    # --- Apply key filters ---
    filters = {}
    if parsed_args.net:
        filters["net"] = parsed_args.net
    if parsed_args.station:
        filters["station"] = parsed_args.station
    if parsed_args.channel:
        filters["channel"] = parsed_args.channel
    if filters:
        print(f"[INFO] Filtering project by: {filters}")
        sp_loaded.filter_project_keys(**filters)

        # --- Apply time filters ---
        min_date, max_date = None, None
        try:
            min_date, max_date = None, None
            try:
                if parsed_args.min_date:
                    min_date = parser.parse(parsed_args.min_date)
                if parsed_args.max_date:
                    max_date = parser.parse(parsed_args.max_date)
            except ValueError as ve:
                print(f"[ERROR] Date format should be: 'YYYY-MM-DD HH:MM:SS.sss'")
                raise ve
            if min_date or max_date:
                print(f"[INFO] Filtering by time range: {min_date} to {max_date}")
                sp_loaded.filter_project_time(starttime=min_date or parser.parse("1900-01-01"),
                                              endtime=max_date or parser.parse("2200-01-01"), verbose=True)
        except ValueError as ve:
            print(f"[ERROR] Date format should be: 'YYYY-MM-DD HH:MM:SS.sss'")
            raise ve

    if len(sp_loaded.project) > 0 and isinstance(sp_loaded, SurfProject):
        start = time.time()  # add "import time" at the top of main.py
        output_dir = make_abs(parsed_args.output_dir)
        picker = PhasenetISP(
            sp_loaded.project,
            amplitude=True,
            min_p_prob=parsed_args.p_thresh,
            min_s_prob=parsed_args.s_thresh,
            output=output_dir,
            device=parsed_args.device,
            verbose=parsed_args.verbose)

        picks = picker.phasenet()
        picks_results = PhasenetUtils.split_picks(picks)
        PhasenetUtils.convert2real(picks_results, output_dir)
        PhasenetUtils.save_original_picks(picks_results, output_dir)
        PhasenetUtils.write_nlloc_format(picks_results, output_dir)
        PhasenetUtils.print_summary(picks_results, len(picks), output_dir, time.time() - start)
    else:
        print("Empty Project, Nothing to pick!")



def _filter_project(sp_loaded, parsed_args):
    """Apply the net/station/channel and time filters shared by the picking commands."""
    from dateutil import parser

    filters = {}
    if parsed_args.net:
        filters["net"] = parsed_args.net
    if parsed_args.station:
        filters["station"] = parsed_args.station
    if parsed_args.channel:
        filters["channel"] = parsed_args.channel
    if filters:
        print(f"[INFO] Filtering project by: {filters}")
        sp_loaded.filter_project_keys(**filters)

    try:
        min_date = parser.parse(parsed_args.min_date) if parsed_args.min_date else None
        max_date = parser.parse(parsed_args.max_date) if parsed_args.max_date else None
    except ValueError as ve:
        print("[ERROR] Date format should be: 'YYYY-MM-DD HH:MM:SS.sss'")
        raise ve
    if min_date or max_date:
        print(f"[INFO] Filtering by time range: {min_date} to {max_date}")
        sp_loaded.filter_project_time(starttime=min_date or parser.parse("1900-01-01"),
                                      endtime=max_date or parser.parse("2200-01-01"), verbose=True)
    return sp_loaded


def _ccpick():
    from surfquakecore.cc_picker.cc_picker import CCPicker
    from surfquakecore.phasenet import pick_output
    from surfquakecore.project.surf_project import SurfProject
    import time

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} ccpick",
        description="Cross-correlation (template matching) picker for P- and S-wave arrivals.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        Scans the project traces with template waveforms stored by the user in a folder
        (obspy correlation_detector). The output is the same as 'surfquake pick' (PhaseNet):
        original_picks.csv, nll_picks.txt and one folder per day (REAL format).

    Templates folder (any ObsPy format: MSEED, SAC, H5, ...). Phase and onset time come from:
        1) 'templates_info.txt' in the folder, if present (whitespace or comma separated):

            # file                   phase  pick_time                  event
            WM.EMAL..HHZ.mseed       P      2024-07-26T06:42:31.520    EV1
            WM.EMAL..HHN.mseed       S      2024-07-26T06:42:34.100    EV1

           pick_time = absolute UTC onset; event (optional) groups the channels of one master
           event in network mode. Templates are used as they are (already cut).

        2) otherwise, the SurfQuake pick header of each trace (stats.picks), e.g. H5 files written
           with the 'write' command of the plotting tool after picking. Every trace with a P and/or
           S pick becomes a template, cut to [pick - pre_pick, pick + post_pick]. Network mode: all
           templates in the same (sub)folder are one master event (one subfolder per event).

        Template ids NET.STA.CHA must match the data (location code is ignored).

    Modes:
        simple   one template = one channel, threshold on the correlation coefficient
        network  Gibbons & Ringdal (2006, GJI 165, 149-166): scaled network correlation
                 coefficient, per-channel picks from local maxima, ratio test and optional
                 plane-wave slowness test. Also writes ccpick_detections.csv.

    Usage Example:
        > surfquake ccpick -f ./my_project.json -t ./templates -o ./picks_cc
        > surfquake ccpick -f ./my_project.json -t ./templates -o ./picks_cc --mode network -th 6

    Key Arguments:
        -f,  --project_file     [REQUIRED]  Path to your seismic project file
        -t,  --template_dir     [REQUIRED]  Folder with the templates (see above)
        -o,  --output_dir       [REQUIRED]  Directory to save pick results
             --mode             [OPTIONAL]  simple | network (default: simple)
        -th, --threshold        [OPTIONAL]  simple: correlation (default 0.7)
                                            network: scaled coefficient (default 6.0)
             --fmin / --fmax    [OPTIONAL]  Bandpass for data and templates (default 2 / 15 Hz)
             --distance         [OPTIONAL]  Minimum time between picks (default 2.0 s)
             --save_cc          [OPTIONAL]  Folder where the correlation traces are saved for review (H5)
             --save_cc_mode     [OPTIONAL]  detections: one file per detection, +-window (default)
                                            full: whole correlation traces, one file per template and day
             --save_cc_window   [OPTIONAL]  Half window (s) saved around each detection (default 30)
             --pre_pick         [OPTIONAL]  Header picks only: seconds kept before the pick (default 1.0)
             --post_pick        [OPTIONAL]  Header picks only: seconds kept after the pick (default 4.0)
        -n,  --net / -s, --station / -ch, --channel / --min_date / --max_date
                                [OPTIONAL]  Project filters, same as 'pick'
        -v,  --verbose          [OPTIONAL]  Enable detailed logging

    Network mode only:
             --scc_a / --scc_b  Background windows of the scaled coefficient (default 1.0 / 2.5 s)
             --min_ratio        Minimum C_A / mean(C_j^L) (default 0.58)
             --min_channel_cc   Minimum channel correlation to write a pick (default 0.3)
             --lag_win          Half window to search each channel maximum (default 0.5 s)
             --min_channels     Minimum template channels present in the data (default 3)
             --inventory        StationXML, enables the slowness test (small aperture arrays)
             --max_slowness     Maximum plane-wave slowness, s/km (default 0.04)
             --master_mag       Magnitude of the master event(s) -> magnitude per detection

    Reviewing the correlation (--save_cc):
        H5 files (SurfQuake format) in <save_cc>/YYYYMMDD/, readable with the plotting tool. Each
        detection is marked in the trace header (stats.picks). Network mode saves every channel
        correlation (data ids), their average C_A (CC.<template>..AVG) and the scaled coefficient
        (CC.<template>..SCC); detections rejected by the ratio or slowness test are saved too, with
        the reason in the file name and in the marks. stats.ccpick holds the detection values.
        Whole days are large (about 35 MB per trace and day at 100 Hz).

    Reference:
        Gibbons & Ringdal (2006). The detection of low magnitude seismic events using
        array-based waveform correlation, Geophysical Journal International, 165, 149-166.

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
    """
    )

    arg_parse.usage = ("Run cross-correlation picker: -f [project file] -t [templates folder] "
                       "-o [pick saving directory] --mode [simple|network] -th [threshold]")

    arg_parse.add_argument("-f", "--project_file", help="Path to your project file", type=str, required=True)
    arg_parse.add_argument("-t", "--template_dir", help="Folder with the templates (+ templates_info.txt or header picks)",
                           type=str, required=True)
    arg_parse.add_argument("-o", "--output_dir", help="Path to directory where picks will be saved",
                           type=str, required=True)
    arg_parse.add_argument("--mode", choices=["simple", "network"], default="simple", help="Picker mode")
    arg_parse.add_argument("-th", "--threshold", type=float, default=None,
                           help="simple: correlation (0.7); network: scaled coefficient (6.0)")
    arg_parse.add_argument("--fmin", type=float, default=2.0, help="Bandpass low corner (Hz)")
    arg_parse.add_argument("--fmax", type=float, default=15.0, help="Bandpass high corner (Hz)")
    arg_parse.add_argument("--distance", type=float, default=2.0, help="Minimum time between picks (s)")
    arg_parse.add_argument("--save_cc", type=str, default=None,
                           help="Folder to save the correlation traces for review (H5)")
    arg_parse.add_argument("--save_cc_mode", choices=["detections", "full"], default="detections",
                           help="detections: window around each detection; full: whole traces")
    arg_parse.add_argument("--save_cc_window", type=float, default=30.0,
                           help="Half window (s) saved around each detection (default 30)")
    arg_parse.add_argument("--pre_pick", type=float, default=1.0,
                           help="Header-pick templates: seconds before the pick (default 1.0)")
    arg_parse.add_argument("--post_pick", type=float, default=4.0,
                           help="Header-pick templates: seconds after the pick (default 4.0)")
    arg_parse.add_argument("--scc_a", type=float, default=1.0, help="Inner limit of background windows (s)")
    arg_parse.add_argument("--scc_b", type=float, default=2.5, help="Outer limit of background windows (s)")
    arg_parse.add_argument("--min_ratio", type=float, default=0.58, help="Minimum C_A / mean(C_j^L)")
    arg_parse.add_argument("--min_channel_cc", type=float, default=0.3, help="Minimum channel correlation")
    arg_parse.add_argument("--lag_win", type=float, default=0.5, help="Half window for channel maxima (s)")
    arg_parse.add_argument("--min_channels", type=int, default=3, help="Minimum channels per template")
    arg_parse.add_argument("--inventory", type=str, default=None, help="StationXML for the slowness test")
    arg_parse.add_argument("--max_slowness", type=float, default=0.04, help="Maximum slowness (s/km)")
    arg_parse.add_argument("--master_mag", type=float, default=None, help="Magnitude of the master event(s)")
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)
    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)
    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)
    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)
    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)
    arg_parse.add_argument("-v", "--verbose", help="Show detailed log output", action="store_true")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    sp_loaded = SurfProject.load_project(path_to_project_file=make_abs(parsed_args.project_file))
    sp_loaded = _filter_project(sp_loaded, parsed_args)

    if not (isinstance(sp_loaded, SurfProject) and len(sp_loaded.project) > 0):
        print("Empty Project, Nothing to pick!")
        return

    inventory = None
    if parsed_args.inventory and parsed_args.mode == "network":
        from obspy import read_inventory
        inventory = read_inventory(make_abs(parsed_args.inventory))

    start = time.time()
    output_dir = make_abs(parsed_args.output_dir)
    picker = CCPicker(
        sp_loaded.project,
        template_dir=make_abs(parsed_args.template_dir),
        mode=parsed_args.mode,
        threshold=parsed_args.threshold,
        fmin=parsed_args.fmin,
        fmax=parsed_args.fmax,
        distance=parsed_args.distance,
        scc_a=parsed_args.scc_a,
        scc_b=parsed_args.scc_b,
        min_ratio=parsed_args.min_ratio,
        min_channel_cc=parsed_args.min_channel_cc,
        lag_win=parsed_args.lag_win,
        min_channels=parsed_args.min_channels,
        inventory=inventory,
        max_slowness=parsed_args.max_slowness if inventory is not None else None,
        master_mag=parsed_args.master_mag,
        pre_pick=parsed_args.pre_pick,
        post_pick=parsed_args.post_pick,
        save_cc=make_abs(parsed_args.save_cc) if parsed_args.save_cc else None,
        save_cc_mode=parsed_args.save_cc_mode,
        save_cc_window=parsed_args.save_cc_window,
        amplitude=True,
        output=output_dir,
        verbose=parsed_args.verbose)

    picks_results = picker.pick()
    pick_output.convert2real(picks_results, output_dir)
    pick_output.save_original_picks(picks_results, output_dir)
    pick_output.write_nlloc_format(picks_results, output_dir)
    if parsed_args.mode == "network":
        print(f"[INFO] Detections saved in {picker.write_detections(output_dir)}")
    if parsed_args.save_cc:
        print(f"[INFO] {picker.n_cc_files} correlation file(s) saved in {make_abs(parsed_args.save_cc)}")
    pick_output.print_summary(picks_results, picker.n_files, output_dir, time.time() - start,
                              title=f"ccpick ({parsed_args.mode})")


def _polarity():
    from surfquakecore.project.surf_project import SurfProject
    from surfquakecore.first_polarity.get_pol import RunPolarity

    parser = ArgumentParser(
        prog="surfquake polarity",
        description="Determines Polarities from P-wave first motion",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
            Automatic P-wave first motion polarity determination. The inputs are the project and the picking file in 
            nonlinloc pick format (i.e., might be generated using command pick). 
            Output is an edited pick file with polarities.

        Reference:
            Chakraborty, M., Cartaya, C. Q., Li, W., Faber, J., Rümpker, G., Stoecker, H., & Srivastava, N. (2022). 
            PolarCAP–A deep learning approach for first motion polarity classification of earthquake waveforms. 
            Artificial Intelligence in Geosciences, 3, 46-52.

        Key Arguments:
        -p, --project_file_path     [REQUIRED] Path to a surfquake project
        -f, --picking_file_path     [REQUIRED] Path to a picking files
        -o, --output_file_path      [REQUIRED] Path to the new picking file edited with polarities
        -t, --thresh                [OPTIONAL] Threshold for Polarity declaration 


        Example usage:
        > surfquake polarity -f ./nll_picks.txt -p ./project_file.pkl -o ./nll_picks_polarities.txt -t 0.95 

        """
    )

    parser.add_argument("-p", "--project_file_path", required=True, help="Path to SurfProject .pkl")
    parser.add_argument("-f", "--picking_file_path", required=True, help="path to picking file", type=str)
    parser.add_argument("-o", "--output_file_path", required=True, help="output file", type=str)
    parser.add_argument("-t", "--thresh", required=False, help="P-wave threshold", type=float, default=0.9)

    args = parser.parse_args()

    picking_file = make_abs(args.picking_file_path)
    project_file = make_abs(args.project_file_path)
    output_file = make_abs(args.output_file_path)

    project = SurfProject.load_project(project_file)
    RunPolarity(project, picking_file, output_file, args.thresh).send_polarities()


def _focmec():
    from surfquakecore.utils.os_utils import OSutils

    parser = ArgumentParser(
        prog="surfquake focmec",
        description="Focal Mechanism from P-Wave first motion polarity",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:

        FOCal MEChanism determinations (FOCMEC) software  for determining and 
        displaying double-couple earthquake focal mechanisms using the polarity and amplitude ratios of P and S waves.

        Reference:
        Snoke, J. A. (2003). “FOCMEC: Focal Mechanism Determinations.” 
        International Handbook of Earthquake and Engineering Seismology, Part B, Academic Press, pp. 1629–1630.
        https://seiscode.iris.washington.edu/projects/focmec


        Key Arguments:
        -d, --hyp_folder        [REQUIRED] Path to folder containing hyp files
        -o, --output_folder     [REQUIRED] Path to the output folder
        -a, --accepted          [OPTIONAL] Number of accepted wrong polarities (float, default 1.0)
        -m, --max_solutions     [OPTIONAL] FOCMEC stops after this many acceptable solutions (int, default 1000).
                                If it is reached the search is not complete (a warning is printed)

        Output:
        For every event, the FOCMEC files (*.lst, *.out, *.inp, *.txt) named by origin time, and
        focmec_catalog.txt with one line per event (preferred solution = the most central of the
        minimum-misfit solutions):
            date_id;latitude;longitude;depth_km;plane_1_strike;plane_1_dip;plane_1_slip_rake;
            plane_2_...;P_axis_...;T_axis_...;misfit;number_of_polarities;azimuthal_gap;number_of_solutions;
            number_of_best_solutions;axes_spread
        This file can be used as the focal mechanisms file of 'surfquake source' (-f).

        Example usage:
        > surfquake focmec -d ./folder_hyp_path -a 1.0 -o ./output_folder
        > surfquake focmec -d ./folder_hyp_path -a 1.0 -m 20000 -o ./output_folder

        """
    )

    from surfquakecore.first_polarity.first_polarity import FirstPolarity
    parser.add_argument("-d", "--hyp_folder", required=True, help="path to folder containing hyp files",
                        type=str)
    parser.add_argument("-a", "--accepted", required=False, help="Number of accepted wrong polarities",
                        type=float, default=1.0)
    parser.add_argument("-m", "--max_solutions", required=False,
                        help="Maximum number of acceptable solutions of FOCMEC", type=int, default=1000)
    parser.add_argument("-o", "--output_folder", required=True, help="output folder", type=str)

    args = parser.parse_args()
    hyp_folder = make_abs(args.hyp_folder)
    output_folder = make_abs(args.output_folder)
    files_list = FirstPolarity.find_hyp_files(hyp_folder)

    if len(files_list) == 0:
        print("No files *hyp to compute focmec")
        return

    # Reset the output case of exist
    OSutils.delete_folder_contents(output_folder)
    lst_files = []
    for file in files_list:
        try:
            header = FirstPolarity.set_head(file)
            if file is not None:
                file_input = FirstPolarity().create_input(file, header)

                if FirstPolarity.check_no_empty(file_input):
                    moved = FirstPolarity().run_focmec(input_focmec_path=file_input,
                                                       num_wrong_polarities=args.accepted,
                                                       new_output_path=output_folder,
                                                       max_solutions=args.max_solutions)
                    lst_files.append(str(moved["lst"]))
        except Exception as e:
            print(f"Error processing file {file}: {e}")
            traceback.print_exc()

    # One line per event with the preferred solution (input of 'surfquake source -f')
    if lst_files:
        catalog = FirstPolarity().write_catalog(lst_files, os.path.join(output_folder, "focmec_catalog.txt"))
        print(catalog[["date_id", "plane_1_strike", "plane_1_dip", "plane_1_slip_rake",
                       "number_of_polarities", "axes_spread"]].to_string(index=False))
    else:
        print("No event with polarities: focmec_catalog.txt not written")


def _plotmec():
    parser = ArgumentParser(
        prog="surfquake plotmec",
        description="Focal Mechanism from P-wave polarity ",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:

        Plot fault planes, T & P axis, and P-wave polarities.


        Key Arguments:
        -f, --focmec_file           [OPTIONAL] Path to a specific *.lst file (focmec output)
        -d, --focmec_folder_path    [OPTIONAL] Path to folder with all *.lst files (focmec output)
        -o, --output_folder         [REQUIRED] Path to the output folder
        -a, --all_solutions         [OPTIONAL] If set, all searching fault planes will be plot
        -p, --plot_polarities       [OPTIONAL] If plot P-Wave polarities on the beachball
        -m, --format                [OPTIONAL] Format output plot (defaults pdf)

        Example usage:

        > surfquake plotmec -d ./focmec_folder_path -o ./output_folder
        > surfquake plotmec -f ./focmec_file_path.lst -o ./output_folder -p -a -m pdf

        if output is not provided the beachball of the focal mechanism will be shown on screen, 
        but if user provide output folder, the beach ball plot will be saved in the folder

        """
    )
    from surfquakecore.first_polarity.first_polarity import FirstPolarity
    parser.add_argument("-f", "--focmec_file", required=False, help="file with focmec.lst solution", type=str)

    parser.add_argument("-d", "--focmec_folder_path", required=False, help="path to folder with all *.lst "
                                                                           "focmec solutions", type=str)
    parser.add_argument("-o", "--output_folder", required=True, help="output folder", type=str)
    parser.add_argument("-p", "--plot_polarities", required=False, help="plot P-Wave polarities", action="store_true")
    parser.add_argument("-a", "--all_solutions", required=False, help="plot all searching fault planes",
                        action="store_true")

    parser.add_argument("-m", "--format", required=False, help="format output plot (defaults pdf)",
                        type=str, default="pdf")

    args = parser.parse_args()

    firstpolarity_manager = FirstPolarity()

    if args.focmec_file:
        focmec_file = make_abs(args.focmec_file)
        focmec_files = [focmec_file]
    else:
        focmec_files = firstpolarity_manager.find_files(make_abs(args.focmec_folder_path))

    format = args.format

    for file in focmec_files:

        # Station, Az, Dip, Motion = firstpolarity_manager.get_dataframe(location_file)
        Station, Az, Dip, Motion = FirstPolarity.extract_station_data(file)
        cat, focal_mechanism = firstpolarity_manager.extract_focmec_info(file)
        file_output_name = FirstPolarity.extract_name(file)

        if args.output_folder:
            output_folder = make_abs(args.output_folder)
            name_str = os.path.basename(file)[:-3] + format
            output_folder_file = os.path.join(output_folder, name_str)
        else:
            output_folder_file = None

        Plane_A = focal_mechanism.nodal_planes.nodal_plane_1
        strike_A = Plane_A.strike
        dip_A = Plane_A.dip
        rake_A = Plane_A.rake
        extra_info = firstpolarity_manager.parse_solution_block(focal_mechanism.comments[0]["text"])
        P_Trend = extra_info['P,T']['Trend']
        P_Plunge = extra_info['P,T']['Plunge']
        T_Trend = extra_info['P,N']['Trend']
        T_Plunge = extra_info['P,N']['Plunge']

        misfit_first_polarity = focal_mechanism.misfit
        azimuthal_gap = focal_mechanism.azimuthal_gap
        number_of_polarities = focal_mechanism.station_polarity_count
        if args.all_solutions:
            solution_collection = cat[0]["focal_mechanisms"]
        else:
            solution_collection = None

        #
        first_polarity_results = {"First_Polarity": ["Strike", "Dip", "Rake", "misfit_first_polarity", "azimuthal_gap",
                                                     "number_of_polarities", "P_axis_Trend", "P_axis_Plunge",
                                                     "T_axis_Trend", "T_axis_Plunge"],
                                  "results": [strike_A, dip_A, rake_A, misfit_first_polarity, azimuthal_gap,
                                              number_of_polarities, P_Trend, P_Plunge, T_Trend, T_Plunge]}

        FirstPolarity.print_first_polarity_info(file_output_name, first_polarity_results)
        FirstPolarity.drawFocMec(strike_A, dip_A, rake_A, Station, Az, Dip, Motion, P_Trend, P_Plunge,
                                 T_Trend, T_Plunge, output_folder_file, plot_polarities=args.plot_polarities,
                                 solution_collection=solution_collection)


def _associate():
    from surfquakecore.real.real_core import RealCore

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} associator",
        description="Use REAL to associate phase picks into unique seismic events.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:
            This command runs the REAL (Rapid Earthquake Association and Location) algorithm
            to group previously detected phase picks into seismic events.

            Picks should be organized per station/channel in standard format
            (the daily folders written by 'surfquake pick').

            Travel times are computed with TauP for the grid of the [TRAVEL_TIME_GRID_SEARCH]
            section of the config file. By default the velocity model distributed with surfquake
            is used; set VELOCITY_MODEL = path/to/model.nd (TauP .nd or .tvel format) in that
            section to use your own model. The table is saved in the working directory and
            reused while the model and the grid do not change.

            If the picks folder contains a pick file with first-motion polarities
            (output of 'surfquake polarity'), they are copied to the associated P picks.
        
            Velocity model (optional, VELOCITY_MODEL in [TRAVEL_TIME_GRID_SEARCH]):
        A 1D model in TauP ".nd" (named discontinuities) format. One line per depth:

            depth(km)  Vp(km/s)  Vs(km/s)  density(g/cm3)  Qp  Qs

        - A discontinuity is written as two lines with the same depth.
        - The line "mantle" marks the Moho ("outer-core" and "inner-core" the core).
        - All the lines must have the same number of columns.
        - The model must reach the centre of the Earth (6371 km): write your own crust
          and copy the deeper part (from "mantle" down) from real/tt_db/mymodel.nd.
        - Avoid low-velocity layers: TauP may find no P or S arrival.

        Example (my_model.nd), a three-layer crust over the surfquake mantle:

               0.00     4.50000   2.60000   2.40000    1456.0     600.0
               3.00     4.50000   2.60000   2.40000    1456.0     600.0
               3.00     5.80000   3.35000   2.65000    1456.0     600.0
              15.00     5.80000   3.35000   2.65000    1456.0     600.0
              15.00     6.40000   3.70000   2.85000    1456.0     600.0
              31.00     6.40000   3.70000   2.85000    1456.0     600.0
            mantle
              31.00     8.11061   4.49094   3.38076    1446.0     600.0
              40.00     8.10119   4.48486   3.37906    1446.0     600.0
            ......      (rest of the lines of mymodel.nd, down to 6371 km)

        and in real_config.ini:

            [TRAVEL_TIME_GRID_SEARCH]
            ...
            VELOCITY_MODEL = ./my_model.nd

    Key Arguments:
        -i, --inventory_file     [REQUIRED] Path to station metadata (XML or RESP)
        -p, --picks_folder       [REQUIRED] Folder containing station pick files
        -c, --config_file        [REQUIRED] Path to REAL .ini configuration file
        -w, --work_dir           [REQUIRED] Working directory for REAL intermediate output
        -s, --save_dir           [REQUIRED] Output directory for associated pick results
        -v, --verbose            [OPTIONAL] Enable detailed logging
    
    Usage Example:
        > surfquake associate -i inventory.xml -p ./picks_folder -c real_config.ini -w ./working_dir -s ./associated_output -v
    
    Reference:
        Zhang et al. (2019), Rapid Earthquake Association and Location,
        Seismological Research Letters, https://doi.org/10.1785/0220190052

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/

        Additional Info:
          - Time file format: https://github.com/Dal-mzhang/LOC-FLOW/blob/main/LOCFLOW-CookBook.pdf
          - REAL guide: https://github.com/Dal-mzhang/REAL/blob/master/REAL_userguide_July2021.pdf
    """
    )

    arg_parse.add_argument("-i", "--inventory_file_path", help="Inventory file (i.e., *xml or dataless",
                           type=str,
                           required=True)

    arg_parse.add_argument("-p", "--data_dir", help="path to data picking folder",
                           type=str,
                           required=True)

    arg_parse.add_argument("-c", "--config_file_path", help="Path to real_config_file.ini",
                           type=str, required=True)

    arg_parse.add_argument("-w", "--work_dir_path", help="Path to working_directory "
                                                         "(Generated Travel Times)", type=str,
                           required=True)

    arg_parse.add_argument("-s", "--save_dir",
                           help="Path to directory where associated picks will be saved", type=str,
                           required=True)

    arg_parse.add_argument("-v", "--verbose", help="information of files included on the project",
                           action="store_true")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    rc = RealCore(make_abs(parsed_args.inventory_file_path), make_abs(parsed_args.config_file_path),
                  make_abs(parsed_args.data_dir),
                  make_abs(parsed_args.work_dir_path), make_abs(parsed_args.save_dir))
    rc.run_real()

    print("End of Events AssociationProcess, please see for results: ", parsed_args.save_dir)


def _locate():
    from surfquakecore.earthquake_location.run_nll import NllManager, Nllcatalog

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} locate seismic event",
        description="Locate a seismic event using NonLinLoc methodology.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        surfQuake uses a non-linear, global-search approach (NonLinLoc) to locate seismic events.
        The main inputs are:
            • A pick file in NonLinLoc format
            • A travel-time 'time' folder generated with the `pre-locate` step

        For details on input formats, visit: http://alomax.free.fr/nlloc/

    Usage Example:
        > surfquake locate -i inventory.xml -c locate_config.ini -o ./output_locations -g -s -n 10

    Key Arguments:
        -i, --inventory_file      [REQUIRED] Station metadata (XML, RESP)
        -c, --config_file         [REQUIRED] Path to NonLinLoc .ini configuration
        -o, --output_dir          [REQUIRED] Directory where location results will be saved
        -g, --generate_tt         [REQUIRED] Generate travel time files before location
        -s, --apply_station_corr  [OPTIONAL] Apply station corrections
        -n, --iterations          [OPTIONAL] Number of global search iterations 
                                  (int, number of iterations if stations corrections is set)

    Reference:
        Lomax, A., Michelini, A., Curtis, A. (2009). Earthquake Location: Direct, Global-Search Methods.
        Encyclopedia of Complexity and System Science, Springer. DOI: https://doi.org/10.1007/978-0-387-30440-3

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
        http://alomax.free.fr/nlloc/ (input format and model description)
    """
    )

    arg_parse.add_argument("-i", "--inventory_file_path", help="Inventory file (i.e., *xml or dataless",
                           type=str, required=True)

    arg_parse.add_argument("-c", "--config_file_path", help="Path to nll_config_file.ini", type=str,
                           required=True)

    arg_parse.add_argument("-o", "--out_dir_path", help="Path to output_directory ", type=str,
                           required=True)

    arg_parse.add_argument("-g", "--generate_grid", help="In case first runninng also generate Travel-Times",
                           action="store_true")

    arg_parse.add_argument("-s", "--stations_corrections", help="If you want to iterate to include "
                                                                "stations corrections, default iterations 5",
                           action="store_true")

    arg_parse.add_argument('-n', '--number_iterations', type=int, metavar='N', help='an integer for the '
                                                                                    'number of iterations',
                           required=False)

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    nll_manager = NllManager(make_abs(parsed_args.config_file_path),
                             make_abs(parsed_args.inventory_file_path),
                             make_abs(parsed_args.out_dir_path))

    nll_manager.clean_output_folder()

    if parsed_args.generate_grid:
        print("Generating Velocity Grid")
        nll_manager.vel_to_grid()
        print("Generating Travel-Time Grid")
        nll_manager.grid_to_time()

    print("Starting Locations")
    if parsed_args.stations_corrections:
        if parsed_args.number_iterations:
            num_iter = int(parsed_args.number_iterations)
        else:
            num_iter = 5

        # including stations_corrections
        for i in range(num_iter):
            print("Running Location iteration", i)
            nll_manager.run_nlloc(num_iter=i + 1)

    else:
        nll_manager.run_nlloc()
    print("Finished Locations see output at, ", os.path.join(make_abs(parsed_args.out_dir_path), "loc"))
    nll_catalog = Nllcatalog(make_abs(parsed_args.out_dir_path))
    nll_catalog.run_catalog(make_abs(parsed_args.out_dir_path))
    print("Catalog done, finished process see catalog at ", make_abs(parsed_args.out_dir_path))


def _source():
    from surfquakecore.project.surf_project import SurfProject
    from surfquakecore.magnitudes.source_tools import ReadSource
    from surfquakecore.magnitudes.run_magnitudes import Automag

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} source parameters estimation",
        description="Estimate source parameters using P- and S-wave spectra.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        surfQuake estimates source parameters:
            • Stress Drop
            • Attenuation (Q)
            • Source radius
            • Radiated energy
            • Local (ML) and moment (Mw) magnitudes

        It uses spectral fitting of P- and/or S-wave displacement spectra, following SourceSpec methodology.

    Usage Examples:
        > surfquake source -i inventory.xml -p my_project.pkl -c source_config.csv -l ./nlloc_outputs -o ./source_results
        > surfquake source -i inventory.xml -p my_project.pkl -c source_config.csv -e ./events.csv -o ./source_results
        > surfquake source -i inventory.xml -p my_project.pkl -c source_config.csv -l ./nlloc_outputs -o ./source_results \\
                           -m earth_model.csv -f focal_mechanisms.csv

    Key Arguments:
        -i, --inventory_file     [REQUIRED] Path to station metadata (XML, RESP)
        -p, --project_file       [REQUIRED] Path to project file
        -c, --config_file        [REQUIRED] Configuration for SourceSpec
        -l, --hypocenter_dir     [ONE OF -l / -e] Directory containing NonLinLoc *.hyp files
        -e, --events_file        [ONE OF -l / -e] csv/txt with columns: origin_time, lat, lon, depth (km)
                                 and optionally event_id. Example:
                                     event_id,origin_time,lat,lon,depth
                                     ev001,2022-02-01T02:03:01.250,36.52,-6.31,12.4
        -m, --earth_model        [OPTIONAL] Layered earth model (csv/txt). Columns: top_depth_km;vp;vs;rho
                                 (km/s, km/s, kg/m3). SourceSpec uses the layer at the depth of each
                                 hypocenter for Vp, Vs and density at the source. It replaces vp_source,
                                 vs_source, rho_source and layer_top_depths of the SourceSpec config file.
        -f, --focal_mechanisms   [OPTIONAL] Focal mechanisms (csv/txt). Columns: date_id;plane_1_strike;
                                 plane_1_dip;plane_1_slip_rake (other columns are ignored, e.g. the output
                                 of the moment tensor inversion). Each hypocenter takes the mechanism whose
                                 date_id is the closest to its origin time (see --mech_tolerance) and then
                                 the radiation pattern comes from the mechanism instead of rpp/rps.
        --mech_tolerance         [OPTIONAL] Maximum difference in seconds between the origin time of the
                                 hypocenter and date_id (default: 2.0)
        -o, --output_folder      [REQUIRED] Output folder for source parameter results
        -t, --large_scale        [OPTIONAL] Automatic long cut of teleseismic event waveforms


    Hypocenter file example:

        date_id;lat;lon;depth;event_id
        2022-02-01 02:03:00.276594;42.500311;1.461898;5.297852;20220201_020301
        ....,....,....,....,....,....,....

    Earth model file example:

        top_depth_km;vp;vs;rho
        0.0;4.5;2.6;2400
        2.0;5.8;3.3;2650
        10.0;6.4;3.7;2800
        25.0;7.8;4.4;3200

    Focal Mechanism file example:

        date_id;plane_1_strike;plane_1_dip;plane_1_slip_rake
        2022-02-01 02:03:00.276594;0.70322843602916;29.29677156397083;22.420139345268485

    Reference:
        Satriano, C. (2023). SourceSpec – Earthquake source parameters from P- or S-wave displacement spectra. 
        DOI: https://doi.org/10.5281/ZENODO.3688587

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
        https://sourcespec.readthedocs.io/en/stable/index.html
    """
    )

    arg_parse.add_argument("-i", "--inventory_file_path", help="Inventory file (i.e., *xml or dataless",
                           type=str, required=True)

    arg_parse.add_argument("-p", "--project_file_path", help="Project file path",
                           type=str, required=True)

    arg_parse.add_argument("-c", "--config_file_path", help="Path to source_config_file", type=str,
                           required=True)

    src = arg_parse.add_mutually_exclusive_group(required=True)
    src.add_argument("-l", "--loc_files_path", help="Path to nll_hyp_files", type=str)
    src.add_argument("-e", "--events_file", type=str,
                     help="csv/txt with columns origin_time, lat, lon, depth(km) [, event_id]")

    arg_parse.add_argument("-m", "--earth_model_file", type=str, default=None,
                           help="Layered earth model: columns top_depth_km;vp;vs;rho (optional)")

    arg_parse.add_argument("-f", "--focal_mechanisms_file", type=str, default=None,
                           help="Focal mechanisms: columns date_id;plane_1_strike;plane_1_dip;plane_1_slip_rake "
                                "(optional)")

    arg_parse.add_argument("--mech_tolerance", type=float, default=2.0,
                           help="Maximum seconds between hypocenter origin time and date_id (default 2.0)")

    arg_parse.add_argument("-o", "--output_dir_path", help="Path to output_directory ", type=str,
                           required=True)

    arg_parse.add_argument("-t", "--large_scale",
                           help="If you want a long cut of signals for teleseism events (optional)",
                           action="store_true")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    # load_project #
    sp_loaded = SurfProject.load_project(path_to_project_file=make_abs(parsed_args.project_file_path))
    print(sp_loaded)

    # Running stage
    summary_path_file = os.path.join(make_abs(parsed_args.output_dir_path), "source_summary.txt")

    if parsed_args.large_scale:
        scale = "teleseism"
    else:
        scale = "regional"

    mg = Automag(sp_loaded,
                 make_abs(parsed_args.loc_files_path) if parsed_args.loc_files_path else None,
                 parsed_args.inventory_file_path, parsed_args.config_file_path,
                 make_abs(parsed_args.output_dir_path), scale=scale,
                 events_file=make_abs(parsed_args.events_file) if parsed_args.events_file else None,
                 earth_model_file=(make_abs(parsed_args.earth_model_file)
                                   if parsed_args.earth_model_file else None),
                 mechanisms_file=(make_abs(parsed_args.focal_mechanisms_file)
                                  if parsed_args.focal_mechanisms_file else None),
                 mechanism_tolerance=parsed_args.mech_tolerance)

    mg.estimate_source_parameters()

    rs = ReadSource(make_abs(parsed_args.output_dir_path))
    summary = rs.generate_source_summary()
    rs.write_summary(summary, summary_path_file)


def _mti():
    from surfquakecore.project.surf_project import SurfProject
    from surfquakecore.moment_tensor.sq_isola_tools import BayesianIsolaCore
    from surfquakecore.moment_tensor.mti_parse import WriteMTI

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} Moment Tensor Inversion",
        description="Estimate seismic moment tensors using Bayesian inversion.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        surfQuake provides a simple interface to estimate moment tensors for pre-located earthquakes
        using a Bayesian inversion approach, based on the Bayesian ISOLA method.

    Usage Example:
        surfquake mti -i ./inventory.xml -p ./my_project.pkl -c ./mti_config.ini -o ./mti_output -s

    Key Arguments:
        -i, --inventory_file    [REQUIRED] Path to station metadata file
        -p, --project_file      [REQUIRED] Path to the project file with waveforms and event metadata
        -c, --config_folder     [REQUIRED] Path to the folder with the inversion settings configuration files
        -o, --output_dir        [REQUIRED] Output directory for inversion results
        -s, --save_plots        [OPTIONAL] If set, saves plots of MT solutions and fits
            --save_green        [OPTIONAL] If set, green functions are saved at output_dir/green
            --use_pre_green     [OPTIONAL] If set, green functions are directly load from output_dir/green

    Warning:  --save_green leads over --use_pre_green
    Comments: --use_pre_green, makes only sense for improve an old solution by selecting stations/channels.
              However, green functions are frequency dependent, so do not change the frequency range.

    Reference:
        Vackář et al. (2017). Bayesian ISOLA: New Tool for Automated Centroid Moment Tensor Inversion,
        Geophysical Journal International, 210(2), 693–705. https://doi.org/10.1093/gji/ggx180

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/
    """
    )

    arg_parse.add_argument("-i", "--inventory_file_path", help="Inventory file (i.e., *xml or dataless",
                           type=str, required=True)

    arg_parse.add_argument("-p", "--path_to_project_file", help="Project file generated previoussly with surfquake "
                                                                "project", type=str, required=True)

    arg_parse.add_argument("-c", "--config_folder", help="Path to the folder containing all config files "
                                                             "(one per event)", type=str, required=True)

    arg_parse.add_argument("-o", "--output_dir_path", help="Path to output_directory ", type=str,
                           required=True)

    arg_parse.add_argument("-s", "--save_plots", help=" In case user wants to save all output plots",
                           action="store_true")

    arg_parse.add_argument("--save_green", help=" In case user wants to save green_functions for later use",
                           action="store_true")

    arg_parse.add_argument("--use_pre_green", help=" In want to directly proceed with inversion",
                           action="store_true")

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    sp = SurfProject.load_project(path_to_project_file=make_abs(parsed_args.path_to_project_file))
    print(sp)

    bic = BayesianIsolaCore(
        project=sp,
        inventory_file=make_abs(parsed_args.inventory_file_path),
        output_directory=make_abs(parsed_args.output_dir_path),
        save_plots=parsed_args.save_plots,
        save_green=parsed_args.save_green,
        use_precalculated_Green=parsed_args.use_pre_green)

    print("Starting Bayesian Inversion")
    bic.run_inversion(mti_config=make_abs(parsed_args.config_folder))

    print("Writing Summary")
    wm = WriteMTI(make_abs(parsed_args.output_dir_path))
    wm.mti_summary()
    print("End of process, please review output directory")


def _csv2xml():
    from surfquakecore.utils.create_station_xml import Convert

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} Convert CSV to StationXML",
        description="Convert a CSV file of station metadata to a StationXML file.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        Convert a CSV station table to StationXML format.

        Required CSV columns:
            Net, Station, Lat, Lon, Elevation, Start_Date, StartTime, End_Date, EndTime

        Date format must follow: '%Y-%m-%d %H:%M:%S'

    Usage Example:
        surfquake csv2xml -c ./stations.csv -r ./resp_files -o ./output_dir -n my_stations.xml

    Key Arguments:
        -c, --csv_file_path          [REQUIRED] Path to input CSV file containing station metadata
        -r, --resp_files_path        [OPTIONAL] Path to RESP files for each station (optional if included in CSV)
        -o, --output_dir             [REQUIRED] Directory where the StationXML will be saved
        -n, --stations_xml_name      [REQUIRED] Desired filename for the output StationXML

    Input file header and first rows:

    Minimal Example:

    Net Station Lat Lon elevation start_date starttime end_date endtime
    WM ARNO 37.0988 -6.7322 117.0 2007-01-01 00:00:00 2050-12-31 23:59:59
    WM AVE 33.2981 -7.4133 230.0 2007-01-01 00:00:00 2050-12-31 23:59:59

    Full example:
    Net Station site_name Lat Lon elevation start_date starttime end_date endtime channel location_code sample_rate azimuth dip depth clock_drift
    WM ARNO ARNO_OBS_01 37.0988 -6.7322 117.0 2007-01-01 00:00:00 2050-12-31 23:59:59 HHZ 00 100.0 0.0 -90.0 0.0 1.2e-7
    WM ARNO ARNO_OBS_01 37.0988 -6.7322 117.0 2007-01-01 00:00:00 2050-12-31 23:59:59 HHN 00 100.0 0.0 0.0 0.0 1.2e-7

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/create_metadata/
    """
    )

    arg_parse.add_argument("-c", "--csv_file_path", help="file containing Net Station Lat Lon elevation "
                                                         "start_date starttime end_date endtime, single spacing",
                           type=str, required=True)

    arg_parse.add_argument("-r", "--resp_files_path", help="Path to the folder containing the response files",
                           type=str, required=False)

    arg_parse.add_argument("-o", "--output_path", help="Path to output xml file)", type=str, required=True)

    arg_parse.add_argument("-n", "--stations_xml_name", help="Name of the xml file to be saved", type=str,
                           required=True)

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    if parsed_args.resp_files_path:
        sc = Convert(make_abs(parsed_args.csv_file_path), resp_files=make_abs(parsed_args.resp_files_path))
    else:
        sc = Convert(make_abs(parsed_args.csv_file_path))
    data_map = sc.create_stations_xml()
    inventory = sc.get_data_inventory(data_map)
    sc.write_xml(make_abs(parsed_args.output_path), parsed_args.stations_xml_name, inventory)


def _buildcatalog():
    from surfquakecore.utils.manage_catalog import (BuildCatalog, WriteCatalog, CATALOG_PICKLE, CATALOG_LOG,
                                                    CATALOG_QUAKEML)

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} buildcatalog",
        description="Build a seismic event catalog by combining SurfQuake outputs.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        The `buildcatalog` tool joins the results of the SurfQuake modules into one ObsPy / QuakeML catalog:
            locate   -> hypocenters, arrivals and picks (*.hyp files, required)
            source   -> ML and Mw (source summary)
            mti      -> moment tensor, centroid and Mw (summary_mti.txt)
            focmec   -> first-polarity focal mechanism (focmec_catalog.txt)

        Each summary row is matched to the hypocenter with the closest origin time within the tolerance (-t).
        When an event has a moment tensor and a first-polarity mechanism, the moment tensor is the preferred one.
        Preferred magnitude: Mw (MTI) > Mw (source) > ML (source).

    Output (in the output folder):
        catalog.xml        QuakeML catalog (self-contained, input of the map plot)
        catalog_obj.pkl    ObsPy Catalog object
        catalog_surf.txt   readable catalog: one line per event, then one block per event
        buildcatalog.log   everything done: files read or skipped, matches, rows matched to no event
        catalog.<ext>      only if -f asks for a format other than QuakeML

    Usage Example:
        surfquake buildcatalog \\
            -e ./loc_folder \\
            -s ./source_summary.txt \\
            -m ./summary_mti.txt \\
            -p ./focmec_catalog.txt \\
            -o ./catalog

    Key Arguments:
        -e, --path_event_files_folder   Folder with the NonLinLoc *.hyp files (searched recursively)
        -s, --path_source_summary_file  [OPTIONAL] Summary of the source module (';' separated)
        -m, --path_mti_summary_file     [OPTIONAL] summary_mti.txt of the mti module
        -p, --path_focmec_catalog       [OPTIONAL] focmec_catalog.txt of the focmec module
        -t, --time_tolerance            [OPTIONAL] Max. seconds between origin time and date_id (default 2.0)
        -f, --catalog_format            [OPTIONAL] Extra output format (e.g. NORDIC, SC3ML); QuakeML is always written
        -o, --path_to_output_folder     Output folder

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/utils/
        ObsPy catalog format info:
        https://projectisp.github.io/surfquaketutorial.github.io/manage_catalog/
    """
    )

    arg_parse.add_argument("-e", "--path_event_files_folder", help="Folder with the NonLinLoc *.hyp files",
                           type=str, required=True)

    arg_parse.add_argument("-s", "--path_source_summary_file", help="Summary file of the source module",
                           type=str, required=False, default=None)

    arg_parse.add_argument("-m", "--path_mti_summary_file", help="summary_mti.txt of the mti module",
                           type=str, required=False, default=None)

    arg_parse.add_argument("-p", "--path_focmec_catalog", help="focmec_catalog.txt of the focmec module "
                                                               "(first-polarity focal mechanisms)",
                           type=str, required=False, default=None)

    arg_parse.add_argument("-t", "--time_tolerance", help="Maximum seconds between the hypocenter origin time and "
                                                          "the date_id of a summary row (default 2.0)",
                           type=float, required=False, default=2.0)

    arg_parse.add_argument("-f", "--catalog_format", help="Extra catalog format; QuakeML (catalog.xml) is always "
                                                          "written. Default QUAKEML", type=str, required=False,
                           default="QUAKEML")

    arg_parse.add_argument("-o", "--path_to_output_folder", help="Output folder", type=str, required=True)

    parsed_args = arg_parse.parse_args()
    output_folder = make_abs(parsed_args.path_to_output_folder)

    try:
        bc = BuildCatalog(loc_folder=make_abs(parsed_args.path_event_files_folder),
                          source_summary_file=make_abs(parsed_args.path_source_summary_file),
                          mti_summary_file=make_abs(parsed_args.path_mti_summary_file),
                          focmec_catalog_file=make_abs(parsed_args.path_focmec_catalog),
                          output_path=output_folder,
                          time_tolerance=parsed_args.time_tolerance,
                          format=parsed_args.catalog_format)
    except (FileNotFoundError, ValueError) as error:
        print(f"buildcatalog: {error}")
        sys.exit(1)

    catalog = bc.build_catalog_loc()
    if len(catalog) == 0:
        print(f"buildcatalog: no event in the catalog, see {os.path.join(output_folder, CATALOG_LOG)}")
        sys.exit(1)

    catalog_path_surf = os.path.join(output_folder, "catalog_surf.txt")
    wc = WriteCatalog(os.path.join(output_folder, CATALOG_PICKLE))
    wc.write_catalog_surf(catalog=None, output_path=catalog_path_surf)
    print(f"Catalog: {os.path.join(output_folder, CATALOG_QUAKEML)}")
    print(f"Readable catalog: {catalog_path_surf}")
    print(f"Log: {os.path.join(output_folder, CATALOG_LOG)}")


def _plotmap():
    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} plotmap",
        description="Seismicity map of a QuakeML catalog.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        Map of the events of a QuakeML catalog (catalog.xml written by buildcatalog, or any QuakeML):
            - epicentres coloured by depth (or origin time) and sized by magnitude
            - depth cross-sections along longitude and latitude
            - focal mechanisms: moment tensor (MTI) and first polarity (FOCMEC) beachballs
            - stations of an inventory
        Basemap: GEBCO topography (WMS); if it does not answer, land and sea in two colours (Natural Earth,
        downloaded once by cartopy and cached); if that is not available either, the sea colour only.
        Map options and event filters (time, region, depth, magnitude, rms, gap, mechanism) go in the config
        file: surfquake make_config -c map_config -o ./configs

    Usage Example:
        surfquake plotmap -q ./catalog/catalog.xml -c ./configs/map_config.ini -i ./stations.xml -o ./map.png
        surfquake plotmap -q ./catalog/catalog.xml --show

    Key Arguments:
        -q, --quakeml        QuakeML catalog (catalog_obj.pkl also accepted)
        -c, --config         [OPTIONAL] map_config.ini (defaults for everything not given)
        -i, --inventory      [OPTIONAL] Station metadata (StationXML, dataless...) to plot the stations
        -o, --output         [OPTIONAL] Figure file (png, pdf, svg, jpg)
        -s, --save_catalog   [OPTIONAL] Write the filtered catalog (QuakeML)
        --show               [OPTIONAL] Open the interactive figure (default when -o is not given)
    """
    )
    arg_parse.add_argument("-q", "--quakeml", help="QuakeML catalog", type=str, required=True)
    arg_parse.add_argument("-c", "--config", help="map_config.ini", type=str, required=False, default=None)
    arg_parse.add_argument("-i", "--inventory", help="Station metadata file", type=str, required=False,
                           default=None)
    arg_parse.add_argument("-o", "--output", help="Figure file (png, pdf, svg, jpg)", type=str, required=False,
                           default=None)
    arg_parse.add_argument("-s", "--save_catalog", help="Write the filtered catalog as QuakeML", type=str,
                           required=False, default=None)
    arg_parse.add_argument("--show", help="Open the interactive figure", action="store_true")
    parsed_args = arg_parse.parse_args()

    import logging
    from surfquakecore.seismic_plot.plot_map import plot_map
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for noisy in ("owslib", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    output = make_abs(parsed_args.output)
    if output:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    try:
        plot_map(make_abs(parsed_args.quakeml), config=make_abs(parsed_args.config),
                 inventory=make_abs(parsed_args.inventory), output=output,
                 show=parsed_args.show or output is None, save_catalog=make_abs(parsed_args.save_catalog))
    except (FileNotFoundError, ValueError) as error:
        print(f"plotmap: {error}")
        sys.exit(1)


def _cat_stats():
    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} cat_stats",
        description="Time evolution of the seismicity of a QuakeML catalog.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        Figure with four panels sharing the time axis:
            a) events per time bin and cumulative number
            b) magnitude of each event and cumulative seismic moment
            c) depth (colour = depth, size = magnitude)
            d) b-value (Aki-Utsu) and magnitude of completeness in a sliding window of events
        The b-value series is also written next to the figure (<figure>_bvalues.csv).
        Optionally, a video of the map in which each event flashes when it occurs and fades with its age.
        Event filters, figure and video options go in the config file:
            surfquake make_config -c stats_config -o ./configs

    Usage Example:
        surfquake cat_stats -q ./catalog/catalog.xml -c ./configs/stats_config.ini -o ./stats.png
        surfquake cat_stats -q ./catalog/catalog.xml -o ./stats.png -v ./evolution.mp4 -i ./stations.xml

    Key Arguments:
        -q, --quakeml     QuakeML catalog (catalog_obj.pkl also accepted)
        -c, --config      [OPTIONAL] stats_config.ini (defaults for everything not given)
        -o, --output      [OPTIONAL] Figure file (png, pdf, svg, jpg)
        -v, --video       [OPTIONAL] Video file: .mp4 (needs ffmpeg, otherwise a .gif is written) or .gif
        -i, --inventory   [OPTIONAL] Station metadata to show the stations in the video
        --show            [OPTIONAL] Open the interactive figure (default when -o and -v are not given)
    """
    )
    arg_parse.add_argument("-q", "--quakeml", help="QuakeML catalog", type=str, required=True)
    arg_parse.add_argument("-c", "--config", help="stats_config.ini", type=str, required=False, default=None)
    arg_parse.add_argument("-o", "--output", help="Figure file", type=str, required=False, default=None)
    arg_parse.add_argument("-v", "--video", help="Video file (.mp4 or .gif)", type=str, required=False,
                           default=None)
    arg_parse.add_argument("-i", "--inventory", help="Station metadata file (video)", type=str, required=False,
                           default=None)
    arg_parse.add_argument("--show", help="Open the interactive figure", action="store_true")
    parsed_args = arg_parse.parse_args()

    import logging
    from surfquakecore.seismic_plot.cat_stats import cat_stats
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for noisy in ("owslib", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    output, video = make_abs(parsed_args.output), make_abs(parsed_args.video)
    for path in (output, video):
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        cat_stats(make_abs(parsed_args.quakeml), config=make_abs(parsed_args.config), output=output,
                  video=video, inventory=make_abs(parsed_args.inventory),
                  show=parsed_args.show or (output is None and video is None))
    except (FileNotFoundError, ValueError) as error:
        print(f"cat_stats: {error}")
        sys.exit(1)


def _buildmticonfig():
    from surfquakecore.moment_tensor.mti_parse import BuildMTIConfigs

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} buildmticonfig",
        description="Write one MTI config (.ini) per catalog event, from a template.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        The `buildmticonfig` tool writes one MTI config file per event of a catalog:
            - [ORIGIN] (date, lat, lon, depth, Mw) is taken from the event (preferred origin; Mw or 3.0)
            - stations, channels and inversion / processing parameters are copied from the template
        The files are named dd_mm_YYYY_HHMMSS.ini and can be run in batch with: surfquake mti -c <output_folder>

        Every filter is optional: a bound not given is not applied, so with no filter every event is written.
        If -g or -p is given, events without magnitude are left out.

    Usage Example:
        All events:
            surfquake buildmticonfig -c ./catalog/catalog.xml -t ./mti_template.ini -o ./mti_configs

        Filtered:
            surfquake buildmticonfig -c ./catalog/catalog.xml -t ./mti_template.ini -o ./mti_configs \\
                -s "01/01/2024, 00:00:00.000" -e "01/02/2024, 00:00:00.000" -l 34.0 -a 36.0 \\
                -d -118.0 -k -116.0 -w 0 -f 20 -g 2.5 -p 6.0

    Required Arguments:
        -c, --catalog_file_path     Catalog: catalog.xml (QuakeML) or catalog_obj.pkl, e.g. from buildcatalog
        -t, --mti_config_template   MTI config template (.ini)
        -o, --output_folder         Folder for the MTI configs (created if it does not exist)

    Optional Filters (bound not given = no limit):
        -s, --starttime   Start time, format "%d/%m/%Y, %H:%M:%S.%f"
        -e, --endtime     End time, same format
        -l, --lat_min     Minimum latitude
        -a, --lat_max     Maximum latitude
        -d, --lon_min     Minimum longitude
        -k, --lon_max     Maximum longitude
        -w, --depth_min   Minimum depth [km]
        -f, --depth_max   Maximum depth [km]
        -g, --mag_min     Minimum magnitude (preferred magnitude)
        -p, --mag_max     Maximum magnitude (preferred magnitude)

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/utils/
    """
    )

    required = arg_parse.add_argument_group("required arguments")
    required.add_argument("-c", "--catalog_file_path", help="catalog.xml (QuakeML) or catalog_obj.pkl",
                          type=str, required=True)
    required.add_argument("-t", "--mti_config_template", help="MTI config template (.ini)", type=str,
                          required=True)
    required.add_argument("-o", "--output_folder", help="folder for the MTI configs (.ini)", type=str,
                          required=True)

    filters = arg_parse.add_argument_group("optional filters (a bound not given is not applied)")
    filters.add_argument("-s", "--starttime", help='start time, "%%d/%%m/%%Y, %%H:%%M:%%S.%%f"', type=str,
                         default=None)
    filters.add_argument("-e", "--endtime", help='end time, "%%d/%%m/%%Y, %%H:%%M:%%S.%%f"', type=str,
                         default=None)
    filters.add_argument("-l", "--lat_min", help="minimum latitude", type=float, default=None)
    filters.add_argument("-a", "--lat_max", help="maximum latitude", type=float, default=None)
    filters.add_argument("-d", "--lon_min", help="minimum longitude", type=float, default=None)
    filters.add_argument("-k", "--lon_max", help="maximum longitude", type=float, default=None)
    filters.add_argument("-w", "--depth_min", help="minimum depth [km]", type=float, default=None)
    filters.add_argument("-f", "--depth_max", help="maximum depth [km]", type=float, default=None)
    filters.add_argument("-g", "--mag_min", help="minimum magnitude", type=float, default=None)
    filters.add_argument("-p", "--mag_max", help="maximum magnitude", type=float, default=None)

    parsed_args = arg_parse.parse_args()

    output_folder = make_abs(parsed_args.output_folder)
    os.makedirs(output_folder, exist_ok=True)

    filter_args = {key: getattr(parsed_args, key) for key in
                   ("starttime", "endtime", "lat_min", "lat_max", "lon_min", "lon_max",
                    "depth_min", "depth_max", "mag_min", "mag_max")}
    active = {key: value for key, value in filter_args.items() if value is not None}
    print("Catalog filters:", active if active else "none (all events)")

    try:
        bmc = BuildMTIConfigs(catalog_file_path=make_abs(parsed_args.catalog_file_path),
                              mti_config=make_abs(parsed_args.mti_config_template),
                              output_path=output_folder)
        bmc.write_mti_ini_file(**filter_args)
    except (FileNotFoundError, ValueError) as error:
        print(f"buildmticonfig: {error}")
        sys.exit(1)

    n_events = len(bmc.catalog) if bmc.catalog is not None else 0
    if n_events == 0:
        print("buildmticonfig: no event passes the filters, no MTI config written")
        sys.exit(1)
    print(f"{n_events} MTI config(s) written in {output_folder}")


def _processing():
    from surfquakecore.data_processing.analysis_events import AnalysisEvents
    from surfquakecore.project.surf_project import SurfProject

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} surfquake processing",
        description="Process or cut waveforms associated with seismic events.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        Process or cut waveforms associated with seismic events.
        You can:
            - Cut traces using event times and headers
            - Apply processing steps (filtering, normalization, etc.)
            - Optionally visualize the waveforms (interactive mode)
            - Apply a user-defined post-processing script before or after plotting
            - Warning: The process will automatically merge traces

    Modes:
        Default  : Interactive mode (plotting + user prompts)
        --auto   : Non-interactive mode (no plots, no prompts, outputs written automatically)

    Post-Script Logic:
        Use `--post_script` to apply a custom script to each event stream.
        Use `--post_script_stage` to control **when** it runs:
            • before : script runs before plotting (good for filtering, editing headers)
            • after  : script runs after plotting (good if picks or metadata are added)

    Usage Example:
        surfquake processing \\
            -p "./project.pkl" \\
            -i inventory.xml \\
            -e events.xml \\
            -c config.yaml \\
            -o ./output_folder \\
            --phases P,S,PcP \\
            --plot_config plot_settings.yaml \\
            --post_script custom_postproc.py \\
            --post_script_stage after

    Key Arguments:
        -p, --project_file         [OPTIONAL] Path to an existing project file
        -w, --wave_files           [OPTIONAL] Path or glob pattern to waveform files
        -f, --fast                 [OPTIONAL] Quick-and-Dirty plotting
        -i, --inventory_file       [OPTIONAL] Station metadata file (XML, RESP)
        -e, --event_file           [OPTIONAL] Event catalog in txt format (columns: date;hour;latitude;longitude;depth;magnitude) 
        -c, --config_file          [OPTIONAL] Processing configuration file (YAML)
        -a, --auto                 [OPTIONAL] Run in automatic mode
        -o, --output_folder        [OPTIONAL] Folder where processed files are saved
        -n, --net                  [OPTIONAL] Project net filter Example: NET1,NET2,NET3
        -s, --station              [OPTIONAL] Project station filter Example: STA1,STA2,STA3
        -ch, --channel,            [OPTIONAL] Project channel filter Example: HHZ,BHN
        -t, --cut_time             [OPTIONAL] pre & post first arrival in seconds (symmetric)
        -cs, --cut_start_time      [OPTIONAL] Cut pre-first arrival in seconds
        -ce, --cut_end_time        [OPTIONAL] Cut post-first arrival in seconds
        -r,  --reference           [OPTIONAL] The pick time for cutting the waveforms is the origin time of the event
        -op, --order_preference    [OPTIONAL] trace_first (default) | stream_first. Controls whether trace-level
                                   steps (rmean, filter, taper...) run before or after stream-level steps
                                   (cross_correlate, rotate, stack...)
        --phases                   [OPTIONAL] Comma-separated list of phases for arrival estimation (e.g., P,S)
        --vel                      [OPTIONAL] Phase speed to estimate the first arrival time (reference for cutting waveform)
        --plot_config              [OPTIONAL] Optional plot configuration file (YAML)
        --post_script              [OPTIONAL] Python script to apply per event stream
        --post_script_stage        [OPTIONAL] When to apply the post-script: before | after (default: before)

    """
    )

    arg_parse.add_argument("-p", "--project_file", help="absolute path to project file", type=str,
                           required=False)

    arg_parse.add_argument(
        "-a", "--auto", help="Run in automatic processing mode (no plotting or prompts) "
                             "saves figures if show_plot: false and plot_output_path are set", action="store_true"
    )

    arg_parse.add_argument("-w", "--wave_files", help="path to waveform files (e.g. './data/*Z')", type=str)

    arg_parse.add_argument("-o", "--output_folder", help="absolute path to output folder. Files are saved here",
                           type=str, required=False)

    arg_parse.add_argument("-i", "--inventory_file", help="stations metadata file.", type=str,
                           required=False)

    arg_parse.add_argument("-c", "--config_file", help="absolute path to config file", type=str,
                           required=False),

    arg_parse.add_argument("-e", "--event_file", help="absolute path to event file", type=str,
                           required=False)

    arg_parse.add_argument("-r", "--reference", help="The pick time for cutting "
                                                     "the waveforms is the origin time of the event",
                           action="store_true", default=False)

    arg_parse.add_argument("--phases", help="Comma-separated list of phases to use for travel "
                                            "time estimation (e.g., P,S,PcP)", type=str, required=False)

    arg_parse.add_argument("--vel", help="Phase speed to estimate the first arriva time ", type=str, required=False)

    arg_parse.add_argument("-n", "--net", help="project net filter", type=str, required=False)

    arg_parse.add_argument("-s", "--station", help="project station filter", type=str, required=False)

    arg_parse.add_argument("-ch", "--channel", help="project channel filter", type=str, required=False)

    arg_parse.add_argument("-t", "--cut_time", help="pre & post first arrival in seconds (symmetric). ",
                           type=float, required=False)

    arg_parse.add_argument("-cs", "--cut_start_time", help="cut pre-first arrival  in seconds", type=float,
                           required=False)

    arg_parse.add_argument("-ce", "--cut_end_time", help="cut post-first arrival  in seconds", type=float,
                           required=False)

    arg_parse.add_argument("--plot_config", help="Path to optional plotting configuration file (.yaml)",
                           type=str)

    arg_parse.add_argument("-f", "--fast", nargs="?", const=True, default=False, type=int, metavar="N",
                           help="Fast plotting")

    arg_parse.add_argument(
        "--post_script",
        help="Path to Python script to apply to each event stream",
        type=str
    )

    arg_parse.add_argument(
        "--post_script_stage",
        help="When to apply the post-script: 'before' or 'after' plotting",
        choices=["before", "after"],
        default="before"
    )

    arg_parse.add_argument(
        "-op", "--order_preference",
        help="'trace_first' (default) runs trace-level steps before stream-level steps; "
             "'stream_first' runs stream-level steps first",
        choices=["trace_first", "stream_first"],
        default="trace_first"
    )

    parsed_args = arg_parse.parse_args()

    reference = "ref" if parsed_args.reference else None

    # Parse phases if provided
    if parsed_args.phases:
        phase_list = [p.strip() for p in parsed_args.phases.split(",") if p.strip()]
        print(f"[INFO] Using phase list: {phase_list}")
    else:
        phase_list = None

    # 1. Estimate the start and end time
    if parsed_args.cut_start_time is not None:
        start = parsed_args.cut_start_time
        end = parsed_args.cut_end_time if parsed_args.cut_end_time is not None else 300
    elif parsed_args.cut_time is not None:
        start = end = parsed_args.cut_time
    else:
        start = end = 300

    # 2. Read and filter project
    filter = {}

    # Filter net
    if parsed_args.net is not None:
        filter['net'] = parsed_args.net

    # Filter station
    if parsed_args.station is not None:
        filter['station'] = parsed_args.station

    # Filter channel
    if parsed_args.channel is not None:
        filter['channel'] = parsed_args.channel

    print(parsed_args.wave_files)
    if parsed_args.wave_files:
        if "," in parsed_args.wave_files:
            # Explicit list of files
            wave_paths = [make_abs(f.strip()) for f in parsed_args.wave_files.split(",") if f.strip()]
            sp = SurfProject(root_path=wave_paths)
            sp.search_files(use_glob=True)
            print(f"[INFO] Using {len(wave_paths)} explicitly listed waveform files.")
        else:
            # Wildcard path # WARNING: Termina in user propm neds to be between " ", example: "./*Z"
            wave_paths = make_abs(parsed_args.wave_files)
            sp = SurfProject(root_path=wave_paths)
            sp.search_files(use_glob=True, verbose=True)
            print(f"[INFO] Found {len(sp.data_files)} waveform files using glob pattern.")

        if not wave_paths:
            raise ValueError("[ERROR] No waveform files found with --wave_files input.")

    elif parsed_args.project_file:

        sp = SurfProject.load_project(parsed_args.project_file)

    else:
        raise ValueError("You must specify either --project_file or --wave_files.")

    if len(filter) > 0:
        sp.filter_project_keys(**filter)

    if parsed_args.event_file is not None:

        # we want to loop over all events or reference times
        sp_sub_projects = sp.split_by_time_spans(event_file=make_abs(parsed_args.event_file), cut_start_time=start,
                                                 cut_end_time=end, verbose=True)
        sd = AnalysisEvents(make_abs(parsed_args.output_folder), make_abs(parsed_args.inventory_file),
                            make_abs(parsed_args.config_file),
                            sp_sub_projects, post_script=make_abs(parsed_args.post_script),
                            post_script_stage=parsed_args.post_script_stage,
                            plot_config_file=make_abs(parsed_args.plot_config), reference=reference,
                            phase_list=phase_list, vel=parsed_args.vel, order_preference=parsed_args.order_preference)
        sd.run_waveform_cutting(cut_start=start, cut_end=end, auto=parsed_args.auto)

    else:

        sd = AnalysisEvents(make_abs(parsed_args.output_folder), make_abs(parsed_args.inventory_file),
                            make_abs(parsed_args.config_file),
                            sp, post_script=make_abs(parsed_args.post_script),
                            post_script_stage=parsed_args.post_script_stage,
                            plot_config_file=make_abs(parsed_args.plot_config),
                            reference=reference, phase_list=phase_list, order_preference=parsed_args.order_preference,
                            fast=parsed_args.fast)
        sd.run_waveform_analysis(auto=parsed_args.auto)


def _processing_daily():
    from surfquakecore.data_processing.analysis_events import AnalysisEvents
    from surfquakecore.project.surf_project import SurfProject
    from dateutil import parser

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} processing continuous waveforms",
        description="Process and cut continuous waveform data",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:
        Cut seismograms and apply processing to continuous waveforms.
        You can perform either or both of these operations.

    Modes:
        Default : Interactive mode (with plotting and prompts)
        --auto  : Non-interactive mode (no plots, no prompts, automatic output)

    Post-Script Logic:
        Use --post_script to apply a custom script per station/day stream.
        Use --post_script_stage to control when the script is applied:
            • before : apply script before plotting (e.g., for filtering or cleanup)
            • after  : apply script after plotting (e.g., to act on manual picks)

    Usage Example:
        surfquake processing_daily -i inventory.xml -c config.yaml -o ./output_folder \\
            --min_date "2024-01-01 00:00:00" --max_date "2024-01-02 00:00:00" --span_seconds  86400 \\
            --plot_config plot_settings.yaml --post_script my_custom.py --post_script_stage after

    Key Arguments:
        -p, --project_file        [REQUIRED] Path to a saved project files
        -f, --fast                [OPTIONAL] Quick-and-Dirty plotting
        -o, --output_folder       [OPTIONAL] Directory for processed output
        -i, --inventory_file      [OPTIONAL] Station metadata (XML/RESP)
        -c, --config_file         [OPTIONAL] Processing configuration (YAML)
        -a, --auto                [OPTIONAL] Run in automatic mode
        -n, --net                 [OPTIONAL] Network code filter
        -s, --station             [OPTIONAL] Station code filter
        -ch, --channel            [OPTIONAL] Channel filter
        -op, --order_preference   [OPTIONAL] trace_first (default) | stream_first. Controls whether trace-level
                                  steps (rmean, filter, taper...) run before or after stream-level steps
                                  (cross_correlate, rotate, stack...)
        --min_date                [OPTIONAL] Filter Start date (format: YYYY-MM-DD HH:MM:SS), DEFAULT min date of the project
        --max_date                [OPTIONAL] Filter End date   (format: YYYY-MM-DD HH:MM:SS), DEFAULT max date of the project
        --time_tolerance          [OPTIONAL] Tolerance in seconds for time filtering, excluded files with smaller time span
        --span_seconds            [OPTIONAL] Select and merge files in sets of time spans, DEFAULT 86400
        --time_segment            [OPTIONAL] If set, process entire time window as a single merged stream of traces
        --plot_config             [OPTIONAL] Optional plotting configuration (YAML)
        --post_script             [OPTIONAL] Path to Python script for custom post-processing
        --post_script_stage       [OPTIONAL] When to apply the post-script: before | after (default: before)

    """
    )

    arg_parse.add_argument("-p", "--project_file", required=True, help="Path to SurfProject .pkl")

    arg_parse.add_argument(
        "-a", "--auto", help="Run in automatic processing mode (no plotting or prompts) "
                             "saves figures if show_plot: false and plot_output_path are set", action="store_true")

    arg_parse.add_argument("-o", "--output_folder", help="Folder to save processed data")

    arg_parse.add_argument("-i", "--inventory_file", required=False, help="stations metadata file")

    arg_parse.add_argument("-c", "--config_file", required=False, help="YAML config for processing")

    arg_parse.add_argument("--plot_config", help="YAML file for plot customization")

    arg_parse.add_argument("--span_seconds", type=int, default=86400,
                           help="Time span to split your dataset (in seconds), default 86400s")

    arg_parse.add_argument("--time_segment", action="store_true",
                           help="If set, process entire time window as a single merged stream of traces")

    arg_parse.add_argument("--time_tolerance", type=int, default=120,
                           help="Tolerance in seconds for time filtering")
    # Filter arguments
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)

    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)

    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)

    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)

    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)

    arg_parse.add_argument("-f", "--fast", nargs="?", const=True, default=False, type=int, metavar="N",
                           help="Fast plotting")

    arg_parse.add_argument(
        "--post_script",
        help="Path to Python script to apply to each event stream",
        type=str
    )

    arg_parse.add_argument(
        "--post_script_stage",
        help="When to apply the post-script: 'before' or 'after' plotting",
        choices=["before", "after"],
        default="before"
    )

    arg_parse.add_argument(
        "-op", "--order_preference",
        help="'trace_first' (default) runs trace-level steps before stream-level steps; "
             "'stream_first' runs stream-level steps first",
        choices=["trace_first", "stream_first"],
        default="trace_first"
    )

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    # --- Load project --

    sp = SurfProject.load_project(parsed_args.project_file)

    # --- Apply key filters ---
    filters = {}
    if parsed_args.net:
        filters["net"] = parsed_args.net
    if parsed_args.station:
        filters["station"] = parsed_args.station
    if parsed_args.channel:
        filters["channel"] = parsed_args.channel
    if filters:
        print(f"[INFO] Filtering project by: {filters}")
        sp.filter_project_keys(**filters)

    # --- Apply time filters ---
    min_date, max_date = None, None

    try:
        if parsed_args.min_date:
            # min_date = datetime.strptime(args.min_date, "%Y-%m-%d %H:%M:%S.%f")
            min_date = parser.parse(parsed_args.min_date)
        if parsed_args.max_date:
            # max_date = datetime.strptime(args.max_date, "%Y-%m-%d %H:%M:%S.%f")
            max_date = parser.parse(parsed_args.max_date)
        if min_date or max_date:
            print(f"[INFO] Filtering by time range: {min_date} to {max_date}")
            sp.filter_project_time(starttime=min_date, endtime=max_date, tol=parsed_args.time_tolerance, verbose=True)
    except ValueError as ve:
        print(f"[ERROR] Date format should be: 'YYYY-MM-DD HH:MM:SS'")
        raise ve

    # --- Decide between time segment or split ---
    if parsed_args.time_segment:
        print(f"[INFO] Running single-segment analysis from {parsed_args.min_date} to {parsed_args.max_date}")
        subprojects = [sp]  # No splitting
    else:
        print(f"[INFO] Splitting into subprojects every {parsed_args.span_seconds} seconds")
        subprojects = sp.split_by_time_spans(
            span_seconds=parsed_args.span_seconds,
            min_date=parsed_args.min_date,
            max_date=parsed_args.max_date,
            file_selection_mode="overlap_threshold",
            verbose=True
        )

    # --- Run processing workflow ---
    ae = AnalysisEvents(
        output=make_abs(parsed_args.output_folder),
        inventory_file=make_abs(parsed_args.inventory_file),
        config_file=make_abs(parsed_args.config_file),
        surf_projects=subprojects,
        plot_config_file=make_abs(parsed_args.plot_config),
        time_segment_start=parsed_args.min_date,
        time_segment_end=parsed_args.max_date,
        post_script=make_abs(parsed_args.post_script),
        post_script_stage=parsed_args.post_script_stage,
        time_segment=parsed_args.time_segment,
        order_preference=parsed_args.order_preference,
        fast=parsed_args.fast)

    ae.run_waveform_analysis(auto=parsed_args.auto)


def _quickproc():
    from surfquakecore.data_processing.analysis_events import AnalysisEvents
    from surfquakecore.project.surf_project import SurfProject

    parser = ArgumentParser(
        prog="surfquake quick",
        description="Quick waveform processing. Designed for rapid, raw file-based workflows.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:
        Process seismic traces.
        You can:
            - Apply processing steps (filtering, normalization, etc.)
            - Optionally visualize the waveforms (interactive mode)
            - Apply a user-defined post-processing script before or after plotting

    Modes:
        Default  : Interactive mode (plotting + user prompts)
        --auto   : Non-interactive mode (no plots, no prompts, outputs written automatically)

    Post-Script Logic:
        Use `--post_script` to apply a custom script to each event stream.
        Use `--post_script_stage` to control **when** it runs:
            • before : script runs before plotting (good for filtering, editing headers)
            • after  : script runs after plotting (good if picks or metadata are added)

        Examples:
            Process waveform files with a config and plot interactively:
                surfquake quick -w "./data/*.mseed" -c ./config.yaml -i ./inventory.xml -o ./out --plot_config plot.yaml

        Key Arguments:
            -w, --wave_files         [REQUIRED | OPTIONAL] Glob pattern or path to waveform files, (not needed if the config has a 'Source' section)
            -f, --fast               [OPTIONAL] Quick-and-Dirty plotting
            -c, --config_file        [OPTIONAL] YAML config defining processing steps
            -i, --inventory_file     [OPTIONAL] Station metadata (StationXML or RESP)
            -o, --output_folder      [OPTIONAL] Directory to save processed traces
            -a, --auto               [OPTIONAL] Run in automatic (non-interactive) mode
            -m, --merge              [OPTIONAL] If merge traces as fist action
            -op, --order_preference  [OPTIONAL] 'trace_first' (default) or 'stream_first' — controls
                                      whether trace-level steps (rmean, filter, taper...) run before
                                      or after stream-level steps (cross_correlate, rotate, stack...)
                --min_date           [OPTIONAL] Filter Start date (format: YYYY-MM-DD HH:MM:SS), DEFAULT None
                --max_date           [OPTIONAL] Filter End date   (format: YYYY-MM-DD HH:MM:SS), DEFAULT None
                --plot_config        [OPTIONAL] Plotting settings YAML
                --post_script        [OPTIONAL] Python script to apply to each stream
                --post_script_stage  [OPTIONAL] When to run post-script: 'before' or 'after' (default: before)
        """
    )

    parser.add_argument("-w", "--wave_files", type=str, required=False, default=None,
                        help="Waveform files. Optional if the config file has a 'Source' section")

    parser.add_argument(
        "-a", "--auto", help="Run in automatic processing mode (no plotting or prompts) "
                             "saves figures if show_plot: false and plot_output_path are set",
        action="store_true")

    parser.add_argument("-c", "--config_file", type=str, required=False)

    parser.add_argument("-i", "--inventory_file", type=str, required=False)

    parser.add_argument("-o", "--output_folder", type=str, required=False)

    parser.add_argument(
        "-m", "--merge", help="if merge traces as fist action", action="store_true")

    parser.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)

    parser.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)

    parser.add_argument("--plot_config", type=str)

    parser.add_argument("--post_script", help="Path to Python script to apply to each event stream",
                        type=str)

    parser.add_argument("-f", "--fast", nargs="?", const=True, default=False, type=int, metavar="N",
                        help="Fast plotting")

    parser.add_argument("--post_script_stage",
                        help="When to apply the post-script: 'before' or 'after' plotting",
                        choices=["before", "after"],
                        default="before")

    parser.add_argument(
        "-op", "--order_preference",
        help="Processing order preference: run trace-level steps before stream-level steps "
             "('trace_first', default) or stream-level steps first ('stream_first')",
        choices=["trace_first", "stream_first"],
        default="trace_first")

    parsed_args = parser.parse_args()
    print(parsed_args)

    generate = parsed_args.wave_files is None

    if generate:
        if not parsed_args.config_file:
            parser.error("Without -w you must give -c with a 'Source' section")
        data_files = []
    else:
        if "," in parsed_args.wave_files or " " in parsed_args.wave_files:
            wave_paths = [make_abs(f.strip()) for f in parsed_args.wave_files.split(",") if f.strip()]
        else:
            wave_paths = make_abs(parsed_args.wave_files)

        # Build project on-the-fly using wildcard path
        data_files = SurfProject.collect_files(root_path=wave_paths)

    # --- Run processing workflow ---
    ae = AnalysisEvents(
        output=make_abs(parsed_args.output_folder),
        inventory_file=make_abs(parsed_args.inventory_file),
        config_file=make_abs(parsed_args.config_file),
        surf_projects=[],
        plot_config_file=make_abs(parsed_args.plot_config),
        post_script=make_abs(parsed_args.post_script),
        post_script_stage=parsed_args.post_script_stage,
        time_segment_start=parsed_args.min_date,
        time_segment_end=parsed_args.max_date,
        order_preference=parsed_args.order_preference,
        fast=parsed_args.fast)

    if generate and not ae.source_config:
        parser.error("No -w given and the config file has no 'Source' section")

    ae.run_fast_waveform_analysis(data_files, auto=parsed_args.auto, merge=parsed_args.merge,
                                  generate=generate)


def _trigg():
    from surfquakecore.coincidence_trigger.coincidence_trigger import CoincidenceTrigger
    from surfquakecore.project.surf_project import SurfProject
    from datetime import timedelta

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} computes coincidence trigger",
        description="Process seismograms in daily files to detect events using coincidence trigger",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
        Process seismograms in daily files to detect events using coincidence trigger. 
        It can be used either SNR, Kurtosis or CWT as Characteristic functions.

        Allen, R. (1982). Automatic phase pickers: Their present use and future prospects. Bulletin of the
        Seismological Society of America, 72(6B), S225-S242.

        Poiata, N., C. Satriano, J.-P. Vilotte, P. Bernard, and K. Obara (2016). Multi-band array detection and 
        location of seismic sources recorded by dense seismic networks,  Geophysical Journal International.,
        205(3), 1548-1573, doi:10.1093/gji/ggw071.

        Cabieces, R., Krüger, F., Garcia-Yeguas, et al., (2020). 
        Slowness vector estimation over large-aperture sparse arrays with the Continuous Wavelet Transform (CWT):
        application to Ocean Bottom Seismometers. Geophysical Journal International, 223(3), 1919-1934.

        Usage Example:
            surfquake trigg -c config.ini -o ./output_folder -ch "HHZ" --min_date "2024-01-01 00:00:00" \\
            --max_date "2024-01-04 00:00:00" --span_seconds  86400 --picking_file ./pick.txt --plot

        Key Arguments:
            -p, --project_file        [REQUIRED] Path to a saved project files
            -o, --output_folder       [REQUIRED] Directory for processed output
            -c, --config_file         [REQUIRED] Processing configuration (YAML)
            -n, --net                 [OPTIONAL] Network code filter
            -s, --station             [OPTIONAL] Station code filter
            -ch, --channel            [OPTIONAL] Channel filter
            --min_date                [OPTIONAL] Filter Start date (format: YYYY-MM-DD HH:MM:SS), DEFAULT min date of the project
            --max_date                [OPTIONAL] Filter End date   (format: YYYY-MM-DD HH:MM:SS), DEFAULT max date of the project
            --span_seconds            [OPTIONAL] Select and merge files in sets of time spans, DEFAULT 86400
            --plot                    [OPTIONAL] Plot events and Characteristic Functions
            --picking_file            [OPTIONAL] I set a picking file this will be separated accoring to found events inside cluster
        """)

    arg_parse.add_argument("-p", "--project_file", required=True, help="Path to SurfProject .pkl")

    arg_parse.add_argument("-o", "--output_folder", required=True, help="Folder to save processed data")

    arg_parse.add_argument("-c", "--config_file", required=True, help="YAML config for processing")

    arg_parse.add_argument("--span_seconds", type=int, default=86400,
                           help="Time span to split your dataset (in seconds), default 86400s")

    # Filter arguments
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)

    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)

    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)

    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)

    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS'",
                           type=str)

    arg_parse.add_argument("--plot", help="plot events & CFs", action="store_true")

    arg_parse.add_argument("--picking_file", help="picking file to split", type=str)

    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    # --- Load project --
    project_file = make_abs(parsed_args.project_file)
    sp = SurfProject.load_project(project_file)

    # --- Apply key filters ---
    filters = {}
    if parsed_args.net:
        filters["net"] = parsed_args.net
    if parsed_args.station:
        filters["station"] = parsed_args.station
    if parsed_args.channel:
        filters["channel"] = parsed_args.channel
    if filters:
        print(f"[INFO] Filtering project by: {filters}")
        sp.filter_project_keys(**filters)

    # --- Decide between time segment or split ---
    info = sp.get_project_basic_info()
    min_date = info["Start"]
    max_date = info["End"]
    dt1 = parse_datetime(min_date)
    dt2 = parse_datetime(max_date)

    diff = abs(dt2 - dt1)
    if diff < timedelta(days=1):
        sp.get_data_files()
        subprojects = [sp]

    else:
        print(f"[INFO] Splitting into subprojects every {parsed_args.span_seconds} seconds")
        subprojects = sp.split_by_time_spans(
            span_seconds=parsed_args.span_seconds,
            min_date=parsed_args.min_date,
            max_date=parsed_args.max_date,
            file_selection_mode="overlap_threshold",
            verbose=True)

    config_file = make_abs(parsed_args.config_file)
    picking_file = make_abs(parsed_args.picking_file)
    output_folder = make_abs(parsed_args.output_folder)

    ct = CoincidenceTrigger(subprojects, config_file, picking_file, output_folder, parsed_args.plot)
    ct.optimized_project_processing()


def _ellipticity():
    from surfquakecore.polarization.ellipticity import Ellipticity
    from surfquakecore.project.surf_project import SurfProject
    from obspy import read_inventory

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} ellipticity",
        description="Rayleigh-wave ellipticity (H/V) from 3-component records with DOP-E",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
        Python port of DOP-E v1.2 (M. Schimmel). For every 3-component station, the S-transform
        of Z/N/E gives the polarization (semi-axes) of the dominant signal at every time and
        frequency. Points with a high degree of elliptical polarization in the vertical plane
        (DOP > dopm) are Rayleigh waves: their H/V ratio is measured and pooled over all
        segments into one H/V curve per station (median and 16-84 percentiles).

        Berbellini, A., Schimmel, M., Ferreira, A. M. G., & Morelli, A. (2018). Constraining S-wave
        velocity using Rayleigh wave ellipticity from polarization analysis of seismic noise.
        Geophysical Journal International, 216(3), 1817-1830.

        Schimmel, M., & Gallart, J. (2004). Degree of polarization filter for frequency-dependent
        signal enhancement through noise suppression. BSSA, 94(3), 1016-1035.

        Usage Example:
            surfquake make_config -c ellip_config -o ./configs
            surfquake ellipticity -p ./project.pkl -c ./configs/ellip_config.ini -o ./ellip_out \\
            -s "ARNO" -i ./metadata.xml

        Components: Z/N/E (Z/1/2 and Z/Y/X are oriented with -i, or renamed), or already
        rotated Z/R/T and L/Q/T (L/Q/T needs the inclination in the header). The azimuth of the
        plane of motion is geographic for Z/N/E, or for Z/R/T with the back-azimuth in the header.

        Instrument response: [Preprocess] remove_response = True (needs -i), with units,
        pre_filt (auto = around [Band] f1-f2) and water_level.

        DOP window: [DOP] wlen = auto (default) = wfac x cycle periods at every frequency;
        wlen = <samples> or wlenf > 0 for the legacy DOP-E windows.

        Output (per station NET.STA.LOC.BAND):
            <id>_<start>.azi_dopm.asc   DOP-E file of every segment (same layout as the Fortran)
            <id>.hv.txt                 freq, n, median H/V, p16, p84
            <id>.hv.png                 H/V curve (if [Output] plot = True)
            <id>.ellip                  all the H/V points (if [Output] pickle = True): re-plot
                                        later with another DOP threshold / time window:
                                        surfquake ellipplot -f <id>.ellip --dopm 0.85

        Key Arguments:
            -p, --project_file        [REQUIRED] Path to a saved project file
            -o, --output_folder       [REQUIRED] Directory for the results
            -c, --config_file         [REQUIRED] Ellipticity configuration (.ini)
            -i, --inventory           [OPTIONAL] StationXML: orient Z/1/2 (OBS) sensors to Z/N/E and
                                      remove the response ([Preprocess] remove_response)
            -n, --net                 [OPTIONAL] Network code filter
            -s, --station             [OPTIONAL] Station code filter
            -ch, --channel            [OPTIONAL] Channel filter (keep the 3 components, e.g. "HH?")
            --min_date                [OPTIONAL] Start date (YYYY-MM-DD HH:MM:SS)
            --max_date                [OPTIONAL] End date   (YYYY-MM-DD HH:MM:SS)
            --span_seconds            [OPTIONAL] Files read and merged at once (in seconds), DEFAULT 86400.
                                      To analyse shorter windows set [Preprocess] segment_length
        """)

    arg_parse.add_argument("-p", "--project_file", required=True, help="Path to SurfProject .pkl")
    arg_parse.add_argument("-o", "--output_folder", required=True, help="Folder for the results")
    arg_parse.add_argument("-c", "--config_file", required=True, help="Ellipticity config (.ini)")
    arg_parse.add_argument("-i", "--inventory", type=str, default=None,
                           help="StationXML to orient the sensors to Z/N/E / remove the response")
    arg_parse.add_argument("--span_seconds", type=int, default=86400,
                           help="Time span to split your dataset (in seconds), default 86400 s")
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)
    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)
    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)
    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)
    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS'", type=str)
    parsed_args = arg_parse.parse_args()
    print(parsed_args)

    sp = SurfProject.load_project(make_abs(parsed_args.project_file))
    filters = {}
    if parsed_args.net:
        filters["net"] = parsed_args.net
    if parsed_args.station:
        filters["station"] = parsed_args.station
    if parsed_args.channel:
        filters["channel"] = parsed_args.channel
    if filters:
        print(f"[INFO] Filtering project by: {filters}")
        sp.filter_project_keys(**filters)

    info = sp.get_project_basic_info()
    diff = abs(parse_datetime(info["End"]) - parse_datetime(info["Start"]))
    if diff.total_seconds() <= parsed_args.span_seconds and not (parsed_args.min_date or parsed_args.max_date):
        sp.get_data_files()
        subprojects = [sp]
    else:
        print(f"[INFO] Splitting into segments of {parsed_args.span_seconds} seconds")
        subprojects = sp.split_by_time_spans(
            span_seconds=parsed_args.span_seconds,
            min_date=parsed_args.min_date,
            max_date=parsed_args.max_date,
            file_selection_mode="overlap_threshold",
            verbose=True)

    inventory = read_inventory(make_abs(parsed_args.inventory)) if parsed_args.inventory else None
    ell = Ellipticity(subprojects, make_abs(parsed_args.config_file), make_abs(parsed_args.output_folder),
                      inventory=inventory)
    ell.run()


def _ellipplot():
    from surfquakecore.polarization.ellipticity import EllipticityResult

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} ellipplot",
        description="Plot saved Rayleigh-wave ellipticity results (.ellip)",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
        surfquake ellipticity writes one <id>.ellip file per station ([Output] pickle = True)
        with every H/V point that passed DOP > dopm. This command plots the H/V curve again,
        optionally with a stricter DOP threshold, a time window or other axes, and can write
        the new curve as text. Several files of the same station (e.g. different months) on
        the same frequency grid are merged into one curve.

        In Python:
            from surfquakecore.polarization.ellipticity import EllipticityResult
            res = EllipticityResult.from_pickle("IU.ANMO.00.BH.ellip")
            res.plot(); c = res.curve(dopm=0.85); t = res.table()

        Usage Example:
            surfquake ellipplot -f ./ellip_out/IU.ANMO.00.BH.ellip
            surfquake ellipplot -f ./ellip_out/IU.ANMO.00.BH.ellip --dopm 0.85 --x period \\
            --save_path ./figs --txt ./figs/ANMO_dop085.hv.txt
            surfquake ellipplot -f ./jan/UP12.ellip ./feb/UP12.ellip --tmin "2023-01-15 00:00:00"

        Key Arguments:
            -f, --files        [REQUIRED] One or more .ellip files (merged into one curve)
                --dopm         [OPTIONAL] DOP threshold, stricter than the one of the run
                --tmin, --tmax [OPTIONAL] Time window of the points ('YYYY-MM-DD HH:MM:SS')
                --x            [OPTIONAL] x axis: frequency (default) or period
                --xscale       [OPTIONAL] log (default) or linear
                --yscale       [OPTIONAL] log (default) or linear
                --log_hv       [OPTIONAL] plot log10(H/V) on a linear axis
                --no_cloud     [OPTIONAL] do not draw every H/V value (grey cloud)
                --save_path    [OPTIONAL] folder or file to save the figure (default: show it)
                --extension    [OPTIONAL] figure format when save_path is a folder (png)
                --txt          [OPTIONAL] write the curve (freq n median p16 p84) to this file
                --info         [OPTIONAL] print a summary of the file(s) and exit
        """)
    arg_parse.add_argument("-f", "--files", nargs="+", required=True, help=".ellip file(s)")
    arg_parse.add_argument("--dopm", type=float, default=None, help="DOP threshold")
    arg_parse.add_argument("--tmin", type=str, default=None, help="start of the time window")
    arg_parse.add_argument("--tmax", type=str, default=None, help="end of the time window")
    arg_parse.add_argument("--x", choices=["frequency", "period"], default="frequency")
    arg_parse.add_argument("--xscale", choices=["log", "linear"], default="log")
    arg_parse.add_argument("--yscale", choices=["log", "linear"], default="log")
    arg_parse.add_argument("--log_hv", action="store_true", help="plot log10(H/V)")
    arg_parse.add_argument("--no_cloud", action="store_true", help="hide the H/V values")
    arg_parse.add_argument("--save_path", type=str, default=None, help="folder or file")
    arg_parse.add_argument("--extension", type=str, default="png", help="figure format")
    arg_parse.add_argument("--txt", type=str, default=None, help="write the curve as text")
    arg_parse.add_argument("--info", action="store_true", help="print a summary and exit")
    parsed_args = arg_parse.parse_args()

    results = [EllipticityResult.from_pickle(make_abs(f)) for f in parsed_args.files]
    for r in results:
        print(f"[INFO] {r}")
    if parsed_args.info:
        return
    res = results[0] if len(results) == 1 else EllipticityResult.merge(results)
    sel = dict(dopm=parsed_args.dopm, tmin=parsed_args.tmin, tmax=parsed_args.tmax)
    if parsed_args.txt:
        res.write_txt(make_abs(parsed_args.txt), **sel)
        print(f"[INFO] curve written to {parsed_args.txt}")
    path = res.plot(make_abs(parsed_args.save_path) if parsed_args.save_path else None,
                    x_axis=parsed_args.x, xscale=parsed_args.xscale, yscale=parsed_args.yscale,
                    log_hv=parsed_args.log_hv, cloud=not parsed_args.no_cloud,
                    extension=parsed_args.extension, **sel)
    if path:
        print(f"[INFO] figure saved to {path}")


def _specplot():
    from surfquakecore.spectral.specrun import TraceSpectrumResult, TraceSpectrogramResult
    from surfquakecore.spectral.cwtrun import TraceCWTResult
    from surfquakecore.spectral.ceprun import TraceCepstrumResult, TraceCepstrogramResult

    parser = ArgumentParser(
        prog="surfquake specplot",
        description="Plot serialized spectral analysis (spectrum, spectrogram, cwt, cepstrum or cepstrogram)",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:
        Plot spectrograms from saved binary files after processing waveforms

        Key Arguments:
            -f, --file         [REQUIRED] Path to the saved file (.sp, .spec, .cwt, .coh, .cep or .ceps)
            -d, --dates        [OPTIONAL] if plot dates at x-axis, otherwise in seconds
            -s, --smooth       [OPTIONAL] if smooth the Time-Frequency plane (Slower way but more pretty)
            -c, --clip         [OPTIONAL] Clipping level in dB for plotting the time-Frequency plane (default -120 dB)
            -v, --vmax_db      [OPTIONAL] Maximum displayed power in dB (default 0 dB)
            -a, --axis_type    [OPTIONAL] Spectrum axis type (Default: loglog, option xlog, ylog & linlin)
                --split        [OPTIONAL] if split the plot into low/high frequency panels
                --cmap         [OPTIONAL] Matplotlib colormap (Default: rainbow).     
                --save_path    [OPTIONAL] Output folder path to automatically save the figure
                --qmin         [OPTIONAL] Cepstrum/cepstrogram: minimum quefrency shown in s (default 5 samples)
                --qmax         [OPTIONAL] Cepstrum/cepstrogram: maximum quefrency shown in s (default all)
                --track        [OPTIONAL] Cepstrogram: overlay the dominant quefrency of every window
                --extension    [OPTIONAL] file extension (Default: format png)

        Examples:
            Plot a saved spectrum:
                surfquake specplot --file ./cut/spec/IU.HKT.00.BHZ.sp

            Plot a saved spectrogram:
                surfquake specplot --file ./cut/spec/IU.HKT.00.BHZ.spec --clip -120.0 --split

            Plot a saved cepstrogram (repetition periods between 0.05 and 2 s):
                surfquake specplot -f ./cut/spec/IU.HKT.00.BHZ.ceps --qmin 0.05 --qmax 2 --track

            Save plot to a file:
                surfquake specplot -f "./spectral/WM.OBS01..SHZ.D.2015.260.cwt" -d --split 
                --smooth --save_path "./spectral/" --cmap "gnuplot2"

        """
    )

    parser.add_argument("--file", "-f", required=True,
                        help="Path to the serialized .sp, .spec, .cwt, .coh, .cep or .ceps file")

    parser.add_argument("--split", nargs="?", const=1.0, default=None, type=float,
                        help=("Split the plot into low/high frequency panels. "
                              "If used without a value, the default cutoff is 1 Hz. ""Example: --split or --split 0.5"))

    parser.add_argument("-v", "--vmax_db", type=float, default=None, required=False,
                        help="Maximum displayed power in dB. Default:  0 dB in Normalize Spec ")

    parser.add_argument("--clip", "-c", type=float, required=False, default=None,
                        help="Minimum displayed power in dB")

    parser.add_argument("--cmap", type=str, default="rainbow",
                        required=False, help="Matplotlib colormap. Default: rainbow")

    parser.add_argument("--axis_type", "-a", type=str, default="loglog",
                        required=False, help="Spectrum axis type (Default: loglog, option xlog, ylog & linlin)")

    parser.add_argument("-s", "--smooth", help="if smooth the Time-Frequency plane", action="store_true")

    parser.add_argument("--save_path", help="Optional folder path to save the figure")

    parser.add_argument("-d", "--dates", help="if plot dates at x-asis", action="store_true")

    parser.add_argument("--qmin", type=float, default=None, required=False,
                        help="Cepstrum/cepstrogram: minimum quefrency shown [s]")

    parser.add_argument("--qmax", type=float, default=None, required=False,
                        help="Cepstrum/cepstrogram: maximum quefrency shown [s]")

    parser.add_argument("--track", help="Cepstrogram: overlay the dominant quefrency", action="store_true")

    parser.add_argument("--extension", type=str, default="png", required=False,
                        help="file format (default png)")

    args = parser.parse_args()
    filepath = args.file
    _, ext = os.path.splitext(filepath)

    ext = ext.lower()

    if ext == ".sp":
        obj = TraceSpectrumResult.from_pickle(filepath)
        obj.plot_spectrum(save_path=args.save_path, axis_type=args.axis_type, type_spec="sp", extension=args.extension)

    elif ext == ".coh":
        obj = TraceCrossSpectralResult.from_pickle(filepath)
        obj.plot(kind="both", axis_type=args.axis_type, alpha=0.05, type_spec="coh", extension=args.extension,
                 save_path=args.save_path)

    elif ext == ".spec":
        obj = TraceSpectrogramResult.from_pickle(filepath)
        obj.plot_spectrogram(save_path=args.save_path, clip=args.clip, plot_date=args.dates,
                             split=args.split, vmax_db=args.vmax_db, cmap=args.cmap, smooth=args.smooth,
                             extension=args.extension, type_spec="spec")

    elif ext == ".cwt":
        obj = TraceCWTResult.from_pickle(filepath)
        obj.plot_cwt(save_path=args.save_path, clip=args.clip, plot_date=args.dates,
                     split=args.split, vmax_db=args.vmax_db, cmap=args.cmap, smooth=args.smooth,
                     extension=args.extension, type_spec="cwt")

    elif ext == ".cep":
        obj = TraceCepstrumResult.from_pickle(filepath)
        obj.plot_cepstrum(qmin=args.qmin, qmax=args.qmax, save_path=args.save_path,
                          type_spec="cep", extension=args.extension)

    elif ext == ".ceps":
        obj = TraceCepstrogramResult.from_pickle(filepath)
        obj.plot_cepstrogram(save_path=args.save_path, qmin=args.qmin, qmax=args.qmax, clip=args.clip,
                             vmax=args.vmax_db, plot_date=args.dates, cmap=args.cmap, smooth=args.smooth,
                             track=args.track, extension=args.extension, type_spec="ceps")
    else:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            "Expected one of: .sp (spectrum), .spec (spectrogram), .cwt (cwt), "
            ".coh (coherence / transfer function), .cep (cepstrum), .ceps (cepstrogram).")


def _beamplot():
    from surfquakecore.arrayanalysis.beamrun import TraceBeamResult
    parser = ArgumentParser(
        prog="surfquake beamplot",
        description="Plot serialized beamforming result and optionally extract peaks",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Key Arguments:
            -f, --file              [REQUIRED] Path to waveform files (.sp, .spec or .cwt)
                --save_path         [OPTIONAL] Output file path to automatically save the figure
                --find_solutions    [OPTIONAL] Automatically find peaks in tn relative power of the beamforming
                --write_path        [OPTIONAL] Path to te output txt file with the automatic solutions
                --baz_range         [OPTIONAL] Filter the automatic search for range of azimuth
                --min_power         [OPTIONAL] Relative Power threshold for searching automatic solutions (default 0.6)

        Examples:
          Plot a saved FK beam:
              surfquake beamplot --file ./output/2024.123.beam

          Detect peaks with regional phase constraints:
              surfquake beamplot --file event.beam --find_solutions regional --write_path solutions.txt

          Use custom slowness constraints:
              surfquake beamplot --file file_path --find_solutions '{"Pn": [0.05, 0.08], "Lg": [0.18, 0.30]}'

          Apply azimuth filtering:
              surfquake beamplot -f file_path --find_solutions regional --baz_range 100 150

          Control minimum power threshold:
              surfquake beamplot -f file_path --find_solutions teleseismic --min_power 0.75
        """
    )

    parser.add_argument("--file", "-f", required=True, help="Path to the .beam file (gzip-pickled TraceBeamResult)")
    parser.add_argument("--save_path", help="Optional path to save the beam figure (e.g., output.png)")
    parser.add_argument("--find_solutions", help="Phase constraint: 'regional', 'teleseismic', or dict string")
    parser.add_argument("--baz_range", nargs=2, type=float, metavar=('MIN', 'MAX'),
                        help="Backazimuth range filter in degrees (e.g., 90 140)")
    parser.add_argument("--min_power", type=float, default=0.6,
                        help="Minimum relative power required to accept a peak (default: 0.6)")
    parser.add_argument("--write_path", help="Append detected peaks to specified TXT file")

    args = parser.parse_args()

    # Load object
    beam_obj = TraceBeamResult.from_pickle(make_abs(args.file))

    # Process peak detection if requested
    if args.find_solutions:
        try:
            baz_range = tuple(args.baz_range) if args.baz_range else None

            # 'regional' / 'teleseismic' shortcuts, or a JSON dict '{"P": [0.05, 0.08], ...}'
            phase_dict = args.find_solutions
            if phase_dict.strip().startswith("{"):
                import json
                try:
                    phase_dict = {name: tuple(limits) for name, limits in json.loads(phase_dict).items()}
                except (ValueError, TypeError) as e:
                    raise ValueError(f"--find_solutions is not a valid JSON dict "
                                     f"like '{{\"P\": [0.05, 0.08]}}': {e}")

            results = beam_obj.detect_beam_peaks(
                phase_dict=phase_dict,
                peak_kwargs={"prominence": 0.1, "distance": 10},
                min_power=args.min_power,
                output_file=args.write_path,
                bazimuth_range=baz_range
            )

            if len(results) > 0:
                total_peaks = sum(len(peaks) for peaks in results.values())
                print(f"[INFO] Found {total_peaks} beam peaks:")
                for phase, peaks in results.items():
                    for t, az, s, pwr in peaks:
                        print(f"  {t} | Phase: {phase:8} | "
                              f"BAz: {az:6.1f}° | S: {s:.3f} s/km | Pow: {pwr:.2f}")

        except Exception as e:
            print(f"[ERROR] Failed to detect peaks: {e}")

    beam_obj.plot_beam(save_path=make_abs(args.save_path) if args.save_path else None)


def _info():
    from surfquakecore.data_processing.processing_methods import print_surfquake_trace_headers
    from surfquakecore.project.surf_project import SurfProject

    parser = ArgumentParser(
        prog="surfquake info",
        description="Prints waveform information ",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:

        Extracts and prints on screen the traces header information

        Key Arguments:
            -w, --wave_files   [REQUIRED] Glob pattern or path to waveform files
            -c, --columns      [OPTIONAL] Number of columns showing traces info (default = 1)

        Example usage:

        > surfquake info -w './data/*.mseed' -c 3
        > surfquake info -w 'trace1.mseed,trace2.mseed' --columns 5

        Supports standard and SurfQuake-extended headers such as picks, references, and geodetic attributes.

    """
    )

    parser.add_argument("-w", "--wave_files", required=True, help="path to waveform files (e.g. './data/*Z')", type=str)
    parser.add_argument("-c", "--columns", help="Number of traces (columns) to show per file (default = 1).",
                        type=int, default=1)

    args = parser.parse_args()

    if "," in args.wave_files or " " in args.wave_files:
        # Explicit list of files
        wave_paths = [make_abs(f.strip()) for f in args.wave_files.split(",") if f.strip()]

    else:
        # Wildcard path
        wave_paths = make_abs(args.wave_files)
    # Build project on-the-fly using wildcard path

    data_files = SurfProject.collect_files(root_path=wave_paths)
    print_surfquake_trace_headers(data_files, max_columns=args.columns)


def _explore():
    from surfquakecore.seismoplot.availability import PlotExplore
    from surfquakecore.project.surf_project import SurfProject
    from dateutil import parser
    from obspy import UTCDateTime

    arg_parse = ArgumentParser(
        prog="surfquake explore",
        description="Explore data availability ",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

    Overview:

    Plot the data availability of your seismogram files

    Key Arguments:
            -w, --wave_files          [OPTIONAL] Glob pattern or path to waveform files
            -p, --project_file_path   [OPTIONAL] Project path file
            -n, --net                 [OPTIONAL] Network code filter (if -p selected)
            -s, --station             [OPTIONAL] Station code filter (if -p selected)
            -ch, --channel            [OPTIONAL] Channel filter (if -p selected)
            --min_date                [OPTIONAL] Filter Start date (format: YYYY-MM-DD HH:MM:SS), DEFAULT min date of the project (if -p selected)
            --max_date                [OPTIONAL] Filter End date   (format: YYYY-MM-DD HH:MM:SS), DEFAULT max date of the project (if -p selected)

    * Either -w or -p must be set     

    Example usage:

    surfquake explore -w './data/*.mseed'
    surfquake explore -p './project.pkl'
    """
    )

    arg_parse.add_argument("-w", "--wave_files", help="path to waveform files (e.g. './data/*Z')", type=str)
    arg_parse.add_argument("-p", "--project_file_path", help="scan files from the project", type=str)
    arg_parse.add_argument("-n", "--net", help="Network code filter", type=str)
    arg_parse.add_argument("-s", "--station", help="Station code filter", type=str)
    arg_parse.add_argument("-ch", "--channel", help="Channel code filter", type=str)
    arg_parse.add_argument("--min_date", help="Start time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)
    arg_parse.add_argument("--max_date", help="End time filter: format 'YYYY-MM-DD HH:MM:SS.sss'", type=str)

    args = arg_parse.parse_args()

    if args.project_file_path:
        project_file_path = make_abs(args.project_file_path)
        sp = SurfProject.load_project(project_file_path)

        # --- Apply key filters ---
        filters = {}
        if args.net:
            filters["net"] = args.net
        if args.station:
            filters["station"] = args.station
        if args.channel:
            filters["channel"] = args.channel
        if filters:
            print(f"[INFO] Filtering project by: {filters}")
            sp.filter_project_keys(**filters)

            # --- Apply time filters (independent of the key filters) ---
        min_date, max_date = None, None
        try:
            if args.min_date:
                min_date = UTCDateTime(parser.parse(args.min_date))
            if args.max_date:
                max_date = UTCDateTime(parser.parse(args.max_date))
        except ValueError as ve:
            print(f"[ERROR] Date format should be: 'YYYY-MM-DD HH:MM:SS.sss'")
            raise ve

        if min_date or max_date:
            # filter_project_time needs both limits: open the missing one
            if min_date is None:
                min_date = UTCDateTime(0)
            if max_date is None:
                max_date = UTCDateTime("2100-01-01")
            print(f"[INFO] Filtering by time range: {min_date} to {max_date}")
            sp.filter_project_time(starttime=min_date, endtime=max_date, verbose=True)

        data_files = sp.get_data_files()


    else:
        if "," in args.wave_files or " " in args.wave_files:
            # Explicit list of files
            wave_paths = [make_abs(f.strip()) for f in args.wave_files.split(",") if f.strip()]

        else:
            # Wildcard path
            wave_paths = make_abs(args.wave_files)
        # Build project on-the-fly using wildcard path

        data_files = SurfProject.collect_files(root_path=wave_paths)
    PlotExplore.data_availability_new(data_files)


def _ppsdDB():
    """
    Command-line interface for creating a DB of Power Density functions
    """

    from surfquakecore.project.surf_project import SurfProject
    from surfquakecore.PPSD.PPSD import PPSDSurf

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} ppsdDB",
        description="Create a DB of Power Spectral Density Functions",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""

        Overview:

            This command creates a file-based database that stores Probability Power Spectral Density Functions (PPSD) 
            in a pickle file. The file is basically a dictionary with keys net, station channel and the 
            ObsPy object with the PPSD.

            - Peterson, J. (1993), Observations and Modeling of Seismic Background Noise, U.S. Geological Survey 
              open-file report 93-322, Albuquerque, N.M.

            - McNamara, D. E. and Buland, R. P. (2004), Ambient Noise Levels in the Continental United States,
              Bulletin of the Seismological Society of America, 94 (4), 1517-1527.


    Key Arguments:
        -p,  --project_file        [REQUIRED] Path to the project file
        -i,  --inventory_file      [REQUIRED] Path to stations metadata (XML or RESP)
        -s,  --save_file           [REQUIRED] Path where the PPSD database (.pkl) will be saved
        -le, --length              [OPTIONAL] Length of data segments passed to PSD, in seconds (default: 3600)
        -ov, --overlap             [OPTIONAL] Overlap percentage between segments (default: 50)
        -sm, --smoothing           [OPTIONAL] PSD smoothing width in octaves at each central freq (default: 1)
        -pr, --period              [OPTIONAL] Period step in octaves (default: 0.125)
        -nt, --net                 [OPTIONAL] Network filter(s) (default: all networks)
        -st, --station             [OPTIONAL] Station filter(s) (default: all stations)
        -ch, --channel             [OPTIONAL] Channel filter(s) (default: all channels)
        -r,  --robust              [OPTIONAL] Keep only files covered by the inventory (default: off)


    Robust mode (--robust):

        Before a file is added to the DB, its channel is checked against the
        inventory. A file is kept only if:
            - NET.STA.LOC.CHN exists in the metadata,
            - a channel epoch covers the file start time,
            - that epoch has an instrument response.
        Rejected files are listed with the reason at the end of the scan.
        Without --robust, every file that passes the filters is added and
        files without valid metadata simply fail later during PPSD processing.

        Example:
            surfquake ppsdDB -p "./project.pkl" -i "./meta/metadata.xml" -s "./output/test.pkl" -ch "HH?" --robust

    Filtering (--net / --station / --channel):

        Each of these three filters accepts ONE OR MORE values, separated by spaces.
        A file is kept if it matches at least one value in EACH filter you specify
        (values within one filter are OR'ed together; net, station and channel
        filters are AND'ed against each other).

        Each value may be an exact code or a Unix-style wildcard pattern:
            *        matches any run of characters
            ?        matches exactly one character
            [ABC]    matches any one of A, B, or C

        Matching is case-insensitive. If a filter is omitted entirely, it
        defaults to "match everything" for that field.

        Examples:
            -ch BHZ               -> only channel BHZ
            -ch BHZ BHN BHE       -> BHZ or BHN or BHE
            -ch "BH*"             -> any channel starting with BH
            -ch "HH?"             -> any 3-character channel starting with HH
            -nt "II" "IU"         -> network II OR IU
            -nt II -st ANMO       -> network II AND station ANMO

        Quote wildcard patterns (e.g. "BH*") so your shell does not expand
        them against local filenames before they reach the program.

        Documentation:
            https://projectisp.github.io/surfquaketutorial.github.io/

        Usage Example:

        surfquake ppsdDB -p "./ppsd_test" -ch "BH*" -i "./meta/metadata.xml" -s "./output/test.pkl"
        """
    )

    arg_parse.add_argument("-p", "--project_file", help="Path to waveform data directory", type=str,
                           required=True)

    arg_parse.add_argument("-i", "--inventory_file", help="Path to the stations metadata", type=str,
                           required=True)

    arg_parse.add_argument("-s", "--save_file", help="Path to file where PPSD DB will be saved", type=str,
                           required=True)

    arg_parse.add_argument("-le", "--length", help="Time window length for processing", type=float,
                           required=False, default=3600.0)

    arg_parse.add_argument("-sm", "--smoothing", help="Smoothing", type=float, required=False,
                           default=1.0)

    arg_parse.add_argument("-ov", "--overlap", help="Overlap", type=float, required=False,
                           default=50.0)

    arg_parse.add_argument("-pr", "--period", help="Period", type=float, required=False,
                           default=0.125)

    arg_parse.add_argument("-nt", "--net", help="Network filter(s), wildcards allowed", type=str,
                           nargs="+", required=False, default=None)

    arg_parse.add_argument("-st", "--station", help="Station filter(s), wildcards allowed", type=str,
                           nargs="+", required=False, default=None)

    arg_parse.add_argument("-ch", "--channel", help="Channel filter(s), wildcards allowed", type=str,
                           nargs="+", required=False, default=None)

    arg_parse.add_argument("-r", "--robust", action="store_true", default=False,
                           help="Only include files whose channel exists in the inventory "
                                "(matching epoch and instrument response)")

    parsed_args = arg_parse.parse_args()
    print("Input Arguments")
    print(parsed_args)

    project_file = make_abs(parsed_args.project_file)
    save_file = make_abs(parsed_args.save_file)
    inventory_file = make_abs(parsed_args.inventory_file)

    print(f"\nCreating PPSD DB")
    print(f"  Project  : {project_file}")
    print(f"  Inventory: {inventory_file}")
    print(f"  Output   : {save_file}")

    sp = SurfProject.load_project(project_file)
    print(sp)

    ppsds = PPSDSurf(files_path=sp, metadata=inventory_file, length=parsed_args.length, smoothing=parsed_args.smoothing,
                     period=parsed_args.period, overlap=parsed_args.overlap)

    ini_dict, size = ppsds.create_dict(net_list=parsed_args.net, sta_list=parsed_args.station,
                                       chn_list=parsed_args.channel, robust=parsed_args.robust)
    print(f"  Found {size} channel file(s) to process.")

    if parsed_args.robust and ppsds.skipped_files:
        print(f"  Robust mode: {len(ppsds.skipped_files)} file(s) skipped (not covered by metadata):")
        for path, seed_id, reason in ppsds.skipped_files:
            print(f"    {seed_id:<20} {reason:<45} {path}")

    if size == 0:
        print("\nNo files to process. Nothing saved.")
        return

    db = ppsds.get_all_values(ini_dict)
    ppsds.save_PPSDs(db, file_name=save_file)
    print(f"\nDone. Database saved to {save_file}")


def _ppsdPlot():
    """
    Command-line interface for plotting a PPSD pickle database.

    Supports three plot modes selected via --mode:
        heatmap    – probability density heatmaps, paginated by station groups
        variation  – diurnal or seasonal noise variation heatmaps
        comparison – overlay mean/median/mode curves across stations/channels
    """

    from surfquakecore.PPSD.plotPPS import plot_ppsds_from_pickle, plot_all_pages, plot_comparison

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} ppsdPlot",
        description="Plot a PPSD pickle database",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
    Overview:

        Reads a PPSD pickle database produced by  ppsdDB  and generates
        publication-quality figures.  Three plot modes are available:

        heatmap    Probability density colormaps (classic PPSD view).
                   One figure per group of --spp stations.  Use --all to
                   iterate automatically over every station group.

        variation  Diurnal or seasonal noise variation shown as a contour
                   plot (mode amplitude vs hour-of-day or month).

        comparison Overlay mean / median / mode curves for a wildcard
                   selection of stations and channels on shared axes.
                   One panel per component (Z, N, E …) or a single panel.

    Key Arguments:
        -d,  --db_file         [REQUIRED] Path to the PPSD pickle database
        -m,  --mode            [REQUIRED] Plot mode: heatmap | variation | comparison
        -sd, --save_dir        [OPTIONAL] Directory to save figures (one per page)
        -sp, --save_path       [OPTIONAL] Single output file path (heatmap p.0 or comparison)
        -sf, --save_format     [OPTIONAL] Figure format: png | pdf | svg          (png)
        -nt, --net             [OPTIONAL] Network wildcard filter                  (*)
        -st, --station         [OPTIONAL] Station wildcard filter                  (*)
        -ch, --channel         [OPTIONAL] Channel wildcard filter, e.g. BH?        (*)
        -t0, --starttime       [OPTIONAL] Start of time window, ISO format
        -t1, --endtime         [OPTIONAL] End of time window, ISO format

      heatmap / variation only:
        --spp                  [OPTIONAL] Stations per page                          (3)
        --page                 [OPTIONAL] Page index (0-based); ignored with --all   (0)
        --all                  [OPTIONAL] Iterate over all station groups
        --variation            [OPTIONAL] Variation type: Diurnal | Seasonal  (Diurnal)
        --mean                 [OPTIONAL] Overlay mean curve
        --mode                 [OPTIONAL] Overlay mode curve
        --nhnm                 [OPTIONAL] Overlay NHNM reference
        --nlnm                 [OPTIONAL] Overlay NLNM reference
        --earthquakes          [OPTIONAL] Overlay earthquake model lines
        --min_mag              [OPTIONAL] Minimum magnitude for eq. models          (0.0)
        --max_mag              [OPTIONAL] Maximum magnitude for eq. models         (10.0)
        --min_dist             [OPTIONAL] Minimum distance for eq. models (km)      (0.0)
        --max_dist             [OPTIONAL] Maximum distance for eq. models (km)   (10000)

      comparison only:
        --stats                [OPTIONAL] Comma-separated list: mean,median,mode   (mean)
        --layout               [OPTIONAL] by_component | single          (by_component)

    Documentation:
        https://projectisp.github.io/surfquaketutorial.github.io/

    Usage examples:
        surfquake ppsdPlot -d "./output/test.pkl" --spp 1 --all -m heatmap --mean --nhnm --nlnm --earthquakes --min_mag 1.0 --max_mag 3.0
        surfquake ppsdPlot -d "./output/test.pkl" -st "OBS01,OBS02" -m heatmap --mean --nhnm --nlnm --earthquakes --min_mag 1.0 --max_mag 3.0
        surfquake ppsdPlot -d "./output/test.pkl"  -m variation --variation Diurnal
        surfquake ppsdPlot -d "./output/test.pkl" -m comparison --mean --nhnm --nlnm
        """
    )

    # ---- required -----------------------------------------------------------
    arg_parse.add_argument(
        "-d", "--db_file",
        help="Path to the PPSD pickle database (.pkl)",
        type=str, required=True,
    )
    arg_parse.add_argument(
        "-m", "--mode",
        help="Plot mode: heatmap | variation | comparison",
        type=str, required=True,
        choices=["heatmap", "variation", "comparison"],
    )

    # ---- output -------------------------------------------------------------
    arg_parse.add_argument(
        "-sd", "--save_dir",
        help="Directory to save figures (one file per page; auto-created)",
        type=str, required=False, default=None,
    )
    arg_parse.add_argument(
        "-sp", "--save_path",
        help="Single output file path (used for page 0 or comparison)",
        type=str, required=False, default=None,
    )
    arg_parse.add_argument(
        "-sf", "--save_format",
        help="Figure format when saving to a directory: png | pdf | svg (default: png)",
        type=str, required=False, default="png",
        choices=["png", "pdf", "svg", "jpg"],
    )
    arg_parse.add_argument(
        "--prefix",
        help="Filename prefix when saving multiple pages (default: ppsd_page)",
        type=str, required=False, default="ppsd_page",
    )

    # ---- station / channel filters ------------------------------------------
    arg_parse.add_argument(
        "-nt", "--net",
        help="Network wildcard filter, comma-separated (default: *)",
        type=str, required=False, default="*",
    )
    arg_parse.add_argument(
        "-st", "--station",
        help="Station wildcard filter, comma-separated (default: *)",
        type=str, required=False, default="*",
    )
    arg_parse.add_argument(
        "-ch", "--channel",
        help="Channel wildcard filter, e.g. BH? or HHZ,BHZ (default: *)",
        type=str, required=False, default="*",
    )

    # ---- time window --------------------------------------------------------
    arg_parse.add_argument(
        "-t0", "--starttime",
        help="Start of time window (ISO 8601, e.g. 2023-01-01T00:00:00)",
        type=str, required=False, default=None,
    )
    arg_parse.add_argument(
        "-t1", "--endtime",
        help="End of time window (ISO 8601, e.g. 2023-03-31T23:59:59)",
        type=str, required=False, default=None,
    )

    # ---- heatmap / variation options ----------------------------------------
    arg_parse.add_argument(
        "--spp",
        help="Stations per page for heatmap/variation mode (default: 3)",
        type=int, required=False, default=3,
        dest="stations_per_page",
    )
    arg_parse.add_argument(
        "--page",
        help="Zero-based page index (default: 0); ignored when --all is set",
        type=int, required=False, default=0,
    )
    arg_parse.add_argument(
        "--all",
        help="Iterate over all station pages (heatmap/variation only)",
        action="store_true", default=False,
        dest="all_pages",
    )
    arg_parse.add_argument(
        "--variation",
        help="Variation type for variation mode: Diurnal | Seasonal (default: Diurnal)",
        type=str, required=False, default="Diurnal",
        choices=["Diurnal", "Seasonal"],
    )

    # ---- statistics overlays ------------------------------------------------
    arg_parse.add_argument(
        "--mean", help="Overlay mean curve on heatmap panels",
        action="store_true", default=False,
    )
    arg_parse.add_argument(
        "--show_mode", help="Overlay mode curve on heatmap panels",
        action="store_true", default=False, dest="show_mode",
    )
    arg_parse.add_argument(
        "--nhnm", help="Overlay NHNM reference curve",
        action="store_true", default=False,
    )
    arg_parse.add_argument(
        "--nlnm", help="Overlay NLNM reference curve",
        action="store_true", default=False,
    )
    arg_parse.add_argument(
        "--earthquakes", help="Overlay earthquake model lines",
        action="store_true", default=False,
    )
    arg_parse.add_argument(
        "--min_mag", help="Minimum magnitude for earthquake models (default: 0.0)",
        type=float, required=False, default=0.0,
    )
    arg_parse.add_argument(
        "--max_mag", help="Maximum magnitude for earthquake models (default: 10.0)",
        type=float, required=False, default=10.0,
    )
    arg_parse.add_argument(
        "--min_dist", help="Minimum distance (km) for earthquake models (default: 0.0)",
        type=float, required=False, default=0.0,
    )
    arg_parse.add_argument(
        "--max_dist", help="Maximum distance (km) for earthquake models (default: 10000)",
        type=float, required=False, default=10000.0,
    )

    # ---- comparison-only options --------------------------------------------
    arg_parse.add_argument(
        "--stats",
        help="Statistics for comparison mode, comma-separated: mean,median,mode "
             "(default: mean)",
        type=str, required=False, default="mean",
    )
    arg_parse.add_argument(
        "--layout",
        help="Panel layout for comparison mode: by_component | single "
             "(default: by_component)",
        type=str, required=False, default="by_component",
        choices=["by_component", "single"],
    )

    parsed_args = arg_parse.parse_args()
    print("Input Arguments")
    print(parsed_args)

    db_file = make_abs(parsed_args.db_file)

    # ---- build station/channel selection dict for heatmap/variation ---------
    # For heatmap and variation we reuse the existing selection=None path
    # (everything) and rely on net/sta/chn filters only for comparison.
    # If the user specified filters for heatmap we warn them to use comparison.

    mode = parsed_args.mode

    # =========================================================================
    if mode in ("heatmap", "variation"):

        plot_mode = "pdf" if mode == "heatmap" else "variation"

        common_kwargs = dict(
            pickle_path=db_file,
            stations_per_page=parsed_args.stations_per_page,
            plot_mode=plot_mode,
            variation=parsed_args.variation,
            starttime=parsed_args.starttime,
            endtime=parsed_args.endtime,
            net_pattern=parsed_args.net,
            sta_pattern=parsed_args.station,
            chn_pattern=parsed_args.channel,
            show_mean=parsed_args.mean,
            show_mode=parsed_args.show_mode,
            show_nhnm=parsed_args.nhnm,
            show_nlnm=parsed_args.nlnm,
            show_earthquakes=parsed_args.earthquakes,
            min_mag=parsed_args.min_mag,
            max_mag=parsed_args.max_mag,
            min_dist=parsed_args.min_dist,
            max_dist=parsed_args.max_dist,
            show=parsed_args.save_dir is None and parsed_args.save_path is None,
        )

        if parsed_args.all_pages:
            plot_all_pages(
                **common_kwargs,
                save_dir=make_abs(parsed_args.save_dir) if parsed_args.save_dir else None,
                save_prefix=parsed_args.prefix,
                save_format=parsed_args.save_format,
            )
        else:
            save_path = make_abs(parsed_args.save_path) if parsed_args.save_path else None
            plot_ppsds_from_pickle(
                **common_kwargs,
                page=parsed_args.page,
                save_path=save_path,
            )

    # =========================================================================
    elif mode == "comparison":

        stats_list = [s.strip() for s in parsed_args.stats.split(",") if s.strip()]
        save_path = make_abs(parsed_args.save_path) if parsed_args.save_path else None

        plot_comparison(
            pickle_path=db_file,
            sta_pattern=parsed_args.station,
            chn_pattern=parsed_args.channel,
            net_pattern=parsed_args.net,
            stats=tuple(stats_list),
            starttime=parsed_args.starttime,
            endtime=parsed_args.endtime,
            show_nhnm=parsed_args.nhnm,
            show_nlnm=parsed_args.nlnm,
            layout=parsed_args.layout,
            show=save_path is None,
            save_path=save_path,
        )


def _ant_create_dict():
    """
    Command-line interface for creating the ANT data dictionary from MiniSEED files.
    """

    import pickle
    from argparse import ArgumentParser, RawDescriptionHelpFormatter
    from obspy import read_inventory
    from surfquakecore.ant.dbstorage import NoiseOrganize

    def make_abs(path):
        return os.path.abspath(os.path.expanduser(path))

    arg_parse = ArgumentParser(
        prog="ant_create_dict",
        description="Scan a MiniSEED archive and build the station/channel data dictionary",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:

            Walks a directory tree of MiniSEED files recursively, reads each file header
            in parallel, and organises the paths into a nested dictionary structured as:

                data_map['nets'][net][sta][chn] = [[net, sta, chn], path1, path2, ...]

            An auxiliary info dictionary is also produced, keyed by net+sta+chn, containing
            the time range, ObsPy inventory selection, and list of individual start times.
            Both objects are serialised together into a single pickle file for consumption
            by the next processing stage (ant process_matrix).

            Wildcard patterns are supported for network, station and channel filters
            using standard Unix shell syntax: *, ?, [ABC].

            The project output of this command can be used as input project file fo ant_process_matrix

        Key Arguments:
            -d,  --data_path       [REQUIRED] Root directory of MiniSEED files (searched recursively)
            -i,  --inventory_file  [REQUIRED] Path to StationXML inventory file
            -s,  --save_file       [REQUIRED] Path where the output pickle will be saved
            -nt, --net             [OPTIONAL] Network filter, wildcards allowed (default: * = all)
            -st, --station         [OPTIONAL] Station filter, wildcards allowed (default: * = all)
            -ch, --channel         [OPTIONAL] Channel filter, wildcards allowed (default: * = all)
            -w,  --workers         [OPTIONAL] Number of parallel header-reading workers (default: cpu_count - 1)

   Filtering (--net / --station / --channel):

        Each of these three filters accepts ONE OR MORE values, separated by spaces.
        A file is kept if it matches at least one value in EACH filter you specify
        (i.e. values within one filter are OR'ed together; net, station and channel
        filters are AND'ed against each other).

        Each individual value may be:
          - an exact code, e.g.            -nt II
          - a Unix-style wildcard pattern:  * matches any run of characters
                                             ? matches exactly one character
                                             [ABC] matches any one of A, B, or C
        Matching is applied per filter against the corresponding header field
        (network code, station code, or channel code) read from each file.

        If a filter is omitted entirely, it defaults to "match everything" for
        that field — you do NOT need to pass "*" explicitly (though you can).

        Examples of what each pattern means:
          -ch BHZ              -> only channel BHZ, nothing else
          -ch BHZ BHN BHE      -> BHZ or BHN or BHE (three exact values, OR'ed)
          -ch "BH*"            -> any channel starting with BH (BHZ, BHN, BHE, ...)
          -ch "HH?"            -> any 3-character channel starting with HH (HHZ, HHN, ...)
          -ch "BH*" "HH?"      -> the UNION of both patterns above
          -nt "II" "IU"        -> network II OR network IU
          -nt II -st ANMO      -> network II AND station ANMO (both must match)

        Quoting wildcards (e.g. "BH*") is recommended so your shell does not
        expand them against local filenames before they reach the program.

        Documentation:
            https://projectisp.github.io/surfquaketutorial.github.io/

        Usage Examples:

            # All stations and channels
            surfquake ant_create_dict -d ./mseed -i ./meta/inventory.xml -s ./output/data_dict.pkl

            # Only broadband verticals on network II
            # (net == II  AND  channel == BHZ)
            surfquake ant_create_dict -d ./mseed -i ./meta/inventory.xml -s ./output/data_dict.pkl \\
                -nt II -ch BHZ

            # Wildcard channel filter, multiple networks
            # (net == II OR IU)  AND  (channel matches BH* OR HH?)
            surfquake ant_create_dict -d ./mseed -i ./meta/inventory.xml -s ./output/data_dict.pkl \\
                -nt "II" "IU" -ch "BH*" "HH?" -w 8
        """
    )

    arg_parse.add_argument("-d", "--data_path",
                           help="Root directory of MiniSEED files (searched recursively)",
                           type=str, required=True)

    arg_parse.add_argument("-i", "--inventory_file",
                           help="Path to StationXML inventory file",
                           type=str, required=True)

    arg_parse.add_argument("-s", "--save_file",
                           help="Path where the output pickle (data_map + info) will be saved",
                           type=str, required=True)

    arg_parse.add_argument("-nt", "--net",
                           help="Network filter, wildcards allowed (default: * = all)",
                           type=str, nargs="*", default=[])

    arg_parse.add_argument("-st", "--station",
                           help="Station filter, wildcards allowed (default: * = all)",
                           type=str, nargs="*", default=[])

    arg_parse.add_argument("-ch", "--channel",
                           help="Channel filter, wildcards allowed (default: * = all)",
                           type=str, nargs="*", default=[])

    arg_parse.add_argument("-w", "--workers",
                           help="Number of parallel header-reading workers (default: cpu_count - 1)",
                           type=int, required=False, default=None)

    parsed_args = arg_parse.parse_args()
    print("Input Arguments")
    print(parsed_args)

    data_path = make_abs(parsed_args.data_path)
    inventory_file = make_abs(parsed_args.inventory_file)
    save_file = make_abs(parsed_args.save_file)

    print(f"\nCreating ANT data dictionary")
    print(f"  Data path : {data_path}")
    print(f"  Inventory : {inventory_file}")
    print(f"  Output    : {save_file}")
    print(f"  Net filter: {parsed_args.net or '* (all)'}")
    print(f"  Sta filter: {parsed_args.station or '* (all)'}")
    print(f"  Chn filter: {parsed_args.channel or '* (all)'}")

    inventory = read_inventory(inventory_file)

    cpu_count = parsed_args.workers or max(1, os.cpu_count() - 1)
    organizer = NoiseOrganize(data_path, inventory, max_workers=cpu_count)

    data_map, size, info = organizer.create_dict(
        net_list=parsed_args.net,
        sta_list=parsed_args.station,
        chn_list=parsed_args.channel,
    )

    print(f"  Found {size} file(s) mapped across {len(data_map['nets'])} network(s).")

    os.makedirs(os.path.dirname(save_file) or ".", exist_ok=True)
    with open(save_file, "wb") as fh:
        pickle.dump({"data_map": data_map, "info": info}, fh)

    print(f"\nDone. Dictionary saved to {save_file}")


def _ant_process_matrix():
    """
    Command-line interface for building frequency-domain matrices from the ANT data dictionary.
    """

    import json
    import pickle
    from argparse import ArgumentParser, RawDescriptionHelpFormatter
    from obspy import read_inventory
    from surfquakecore.ant.process_ant import process_ant

    def make_abs(path):
        return os.path.abspath(os.path.expanduser(path))

    # ------------------------------------------------------------------ #
    # Default config — also used as the template written by --generate    #
    # ------------------------------------------------------------------ #
    DEFAULT_CONFIG = {
        "project_file": "/path/to/output/data_dict.pkl",
        "inventory_file": "/path/to/inventory.xml",
        "output_path": "/path/to/output/matrices",
        "processing_window": 900,
        "f1": 0.005,
        "f2": 0.008,
        "f3": 0.4,
        "f4": 0.45,
        "remove_response": False,
        "units": "VEL",
        "waterlevel": 60.0,
        "decimate": False,
        "new_sampling_rate": 5.0,
        "time_norm": False,
        "method": "running avarage",
        "timewindow": 25.0,
        "whiten": False,
        "freqbandwidth": 0.02,
        "prefilter": False,
        "filter_freqmin": 0.01,
        "filter_freqmax": 0.4,
        "filter_corners": 4
    }

    arg_parse = ArgumentParser(
        prog="ant process_matrix",
        description="Build frequency-domain spectral matrices from a MiniSEED archive",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:

            Reads the data dictionary produced by 'ant create_dict' and processes each
            station/channel entry into a frequency-domain spectral matrix ready for
            cross-correlation. For each net+sta+chn, the daily MiniSEED files are:

                1. Gap-checked and merged
                2. Instrument response removed (optional)
                3. Decimated to a target sampling rate (optional)
                4. Split into time windows of length processing_window seconds
                5. Time-normalised: running average, 1-bit, or PCC (optional)
                6. Spectrally whitened (optional)
                7. Transformed to the frequency domain via rFFT or FFT (PCC)

            Results are saved as pickle files (one per net+sta+chn) in output_path.
            Vertical (Z/H) and horizontal (N/E and equivalents) components are handled
            separately and automatically routed to the correct processing pipeline.

            All processing parameters are supplied through a JSON configuration file.
            Run with --generate to create a pre-filled template.

        JSON config keys:
            project_file       [REQUIRED] Path to the pickle produced by 'ant create_dict'
            inventory_file     [REQUIRED] Path to StationXML inventory file
            output_path        [REQUIRED] Directory where spectral matrix pickles will be saved
            processing_window  [OPTIONAL] Time window length in seconds (default: 900)
            f1                 [OPTIONAL] Response removal pre-filter corner 1 in Hz (default: 0.005)
            f2                 [OPTIONAL] Response removal pre-filter corner 2 in Hz (default: 0.008)
            f3                 [OPTIONAL] Response removal pre-filter corner 3 in Hz (default: 0.4)
            f4                 [OPTIONAL] Response removal pre-filter corner 4 in Hz (default: 0.45)
            remove_response    [OPTIONAL] Remove instrument response, true/false (default: false)
            units              [OPTIONAL] Output units: VEL, DISP, ACC (default: VEL)
            waterlevel         [OPTIONAL] Water level for response removal in dB (default: 60)
            decimate           [OPTIONAL] Decimate to target sampling rate, true/false (default: false)
            new_sampling_rate  [OPTIONAL] Target sampling rate in Hz after decimation (default: 5)
            time_norm          [OPTIONAL] Apply time normalisation, true/false (default: false)
            method             [OPTIONAL] Normalisation method: running avarage, 1 bit, PCC (default: running avarage)
            timewindow         [OPTIONAL] Running-average normalisation window in seconds (default: 128)
            whiten             [OPTIONAL] Apply spectral whitening, true/false (default: false)
            freqbandwidth      [OPTIONAL] Whitening bandwidth in Hz (default: 0.02)
            prefilter          [OPTIONAL] Apply bandpass pre-filter before FFT, true/false (default: false)
            filter_freqmin     [OPTIONAL] Pre-filter minimum frequency in Hz (default: 0.01)
            filter_freqmax     [OPTIONAL] Pre-filter maximum frequency in Hz (default: 0.4)
            filter_corners     [OPTIONAL] Pre-filter number of corners (default: 4)

        Documentation:
            https://projectisp.github.io/surfquaketutorial.github.io/

        Usage Examples:

            # Generate a template config file to fill in
            surfquake ant_process_matrix --generate config_process_matrix.json

            # Run with a filled config
            surfquake ant_process_matrix -c config_process_matrix.json
        """
    )

    arg_parse.add_argument("-c", "--config",
                           help="Path to the JSON configuration file",
                           type=str, required=False, default=None)

    arg_parse.add_argument("--generate",
                           help="Write a template JSON config to the given path and exit",
                           type=str, required=False, default=None, metavar="OUTPUT_JSON")

    parsed_args = arg_parse.parse_args()

    # --- Template generation mode ---
    if parsed_args.generate:
        out = make_abs(parsed_args.generate)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            json.dump(DEFAULT_CONFIG, fh, indent=4)
        print(f"Template config written to {out}")
        return

    if not parsed_args.config:
        arg_parse.error("argument -c/--config is required (or use --generate to create a template)")

    # --- Load and validate config ---
    config_path = make_abs(parsed_args.config)
    with open(config_path) as fh:
        cfg = json.load(fh)

    for key in ("project_file", "inventory_file", "output_path"):
        if key not in cfg:
            raise KeyError(f"Required key '{key}' missing from config {config_path}")

    print("Input Configuration")
    print(json.dumps(cfg, indent=4))

    project_file = make_abs(cfg["project_file"])
    inventory_file = make_abs(cfg["inventory_file"])
    output_path = make_abs(cfg["output_path"])

    print(f"\nProcessing ANT spectral matrices")
    print(f"  Project   : {project_file}")
    print(f"  Inventory : {inventory_file}")
    print(f"  Output    : {output_path}")
    print(f"  Window    : {cfg.get('processing_window', 900)} s")
    print(f"  Resp. rem.: {cfg.get('remove_response', False)}"
          + (f"  ({cfg.get('units', 'VEL')}, WL={cfg.get('waterlevel', 90)})"
             if cfg.get("remove_response") else ""))
    print(f"  Decimation: {cfg.get('decimate', False)}"
          + (f"  (target {cfg.get('new_sampling_rate', 5)} Hz)" if cfg.get("decimate") else ""))
    print(f"  Time norm : {cfg.get('time_norm', False)}"
          + (f"  ({cfg.get('method', 'running avarage')})" if cfg.get("time_norm") else ""))
    print(f"  Whitening : {cfg.get('whiten', False)}")
    print(f"  Pre-filter: {cfg.get('prefilter', False)}"
          + (f"  ({cfg.get('filter_freqmin', 0.01)}–{cfg.get('filter_freqmax', 0.4)} Hz)"
             if cfg.get("prefilter") else ""))

    # --- Load project pickle produced by ant create_dict ---
    with open(project_file, "rb") as fh:
        project = pickle.load(fh)
    data_map = project["data_map"]
    info = project["info"]

    # --- Load inventory ---
    inventory = read_inventory(inventory_file)

    # --- Build param_dict directly from config, applying defaults for missing keys ---
    param_dict = {
        "processing_window": cfg.get("processing_window", 900),
        "f1": cfg.get("f1", 0.005),
        "f2": cfg.get("f2", 0.008),
        "f3": cfg.get("f3", 0.4),
        "f4": cfg.get("f4", 0.45),
        "waterlevel": cfg.get("waterlevel", 60.0),
        "units": cfg.get("units", "VEL"),
        "factor": cfg.get("new_sampling_rate", 5.0),
        "method": cfg.get("method", "running avarage"),
        "timewindow": cfg.get("timewindow", 25.0),
        "freqbandwidth": cfg.get("freqbandwidth", 0.02),
        "remove_responseCB": cfg.get("remove_response", False),
        "decimationCB": cfg.get("decimate", False),
        "time_normalizationCB": cfg.get("time_norm", False),
        "whitheningCB": cfg.get("whiten", False),
        "prefilter": cfg.get("prefilter", False),
        "filter_freqmin": cfg.get("filter_freqmin", 0.01),
        "filter_freqmax": cfg.get("filter_freqmax", 0.4),
        "filter_corners": cfg.get("filter_corners", 4),
    }

    # --- Flatten nested data_map into list_raw and run ---
    os.makedirs(output_path, exist_ok=True)
    processor = process_ant(output_path, param_dict, inventory)
    list_raw = processor.get_all_values(data_map["nets"])

    print(f"  Found {len(list_raw)} channel(s) to process.")

    processor.create_all_dict_matrix(list_raw, info)

    print(f"\nDone. Spectral matrices saved to {output_path}")


def _ant_cross_stack():
    """
    Command-line interface for cross-correlating and stacking ANT spectral matrices.
    """

    import json
    from argparse import ArgumentParser, RawDescriptionHelpFormatter
    from surfquakecore.ant.crossstack import noisestack

    def make_abs(path):
        return os.path.abspath(os.path.expanduser(path))

    # ------------------------------------------------------------------ #
    # Default config — also used as the template written by --generate    #
    # ------------------------------------------------------------------ #
    DEFAULT_CONFIG = {
        "input_path": "/path/to/output/matrices",
        "output_path": "/path/to/output/stacks",
        "channels": ["Z"],
        "stations": [],
        "stack": "Linear",
        "power": 2.0,
        "autocorr": False,
        "min_distance": 1000.0,
        "daily_stacks": False,
        "overlap": 50.0,
        "workers": None,
        "rotate": False,
        "rotate_daily": False
    }

    arg_parse = ArgumentParser(
        prog="ant cross_stack",
        description="Cross-correlate and stack frequency-domain matrices for ANT",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:

            Reads the spectral matrix pickle files produced by 'ant process_matrix'
            and computes cross-correlations for all station pairs, then stacks them.
            For each pair (i, j):

                1. Common days between the two stations are identified
                2. Duplicate days are removed
                3. Frequency-domain matrices are multiplied element-wise (conjugate)
                4. The result is inverse-transformed to the time domain
                5. Windows are stacked: Linear, n-root (nrooth) or Phase-Weighted (PWS)
                6. The stacked cross-correlation is saved as an HDF5 file

            Output subdirectories are created automatically inside output_path:
                stack/          Full stacked cross-correlations (one file per pair)
                stack_daily/    Per-day stacks (only if daily_stacks: true)
                stack_rotated/  ZNE-rotated horizontals (only if rotate: true)

            Note: input_path must point to the directory containing the matrix
            pickle files (the output_path of 'ant process_matrix'). The stack/,
            stack_daily/ and stack_rotated/ subdirectories are created inside
            that same directory.

            All parameters are supplied through a JSON configuration file.
            Run with --generate to create a pre-filled template.

        JSON config keys:
            input_path     [REQUIRED] Directory containing the spectral matrix pickles
            output_path    [REQUIRED] Directory where stack outputs will be written
            channels       [REQUIRED] List of channel suffix(es) to process (e.g. ["Z"] or ["N","E"])
            stations       [OPTIONAL] Station whitelist — empty list [] means all stations
            stack          [OPTIONAL] Stacking method: Linear, PWS, nrooth (default: Linear)
            power          [OPTIONAL] Exponent for PWS or nrooth stacking (default: 2.0)
            autocorr       [OPTIONAL] Include autocorrelations i==j, true/false (default: false)
            min_distance   [OPTIONAL] Maximum inter-station distance in km to include (default: 1000)
            daily_stacks   [OPTIONAL] Save per-day stacks in addition to full stack (default: false)
            overlap        [OPTIONAL] Overlap percentage for daily partial stacks (default: 75)
            workers        [OPTIONAL] Number of parallel worker processes (default: null = cpu_count - 1)
            rotate         [OPTIONAL] Run ZNE rotation after stacking (default: false)
            rotate_daily   [OPTIONAL] Run ZNE rotation on daily stacks after stacking (default: false)

        Documentation:
            https://projectisp.github.io/surfquaketutorial.github.io/

        Usage Examples:

            # Generate a template config file to fill in
            surfquake ant_cross_stack --generate config_cross_stack.json

            # Run with a filled config
            surfquake ant_cross_stack -c config_cross_stack.json
        """
    )

    arg_parse.add_argument("-c", "--config",
                           help="Path to the JSON configuration file",
                           type=str, required=False, default=None)

    arg_parse.add_argument("--generate",
                           help="Write a template JSON config to the given path and exit",
                           type=str, required=False, default=None, metavar="OUTPUT_JSON")

    parsed_args = arg_parse.parse_args()

    # --- Template generation mode ---
    if parsed_args.generate:
        out = make_abs(parsed_args.generate)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            json.dump(DEFAULT_CONFIG, fh, indent=4)
        print(f"Template config written to {out}")
        return

    if not parsed_args.config:
        arg_parse.error("argument -c/--config is required (or use --generate to create a template)")

    # --- Load and validate config ---
    config_path = make_abs(parsed_args.config)
    with open(config_path) as fh:
        cfg = json.load(fh)

    for key in ("input_path", "output_path", "channels"):
        if key not in cfg:
            raise KeyError(f"Required key '{key}' missing from config {config_path}")

    print("Input Configuration")
    print(json.dumps(cfg, indent=4))

    input_path = make_abs(cfg["input_path"])
    output_path = make_abs(cfg["output_path"])
    channels = cfg["channels"]
    stations = cfg.get("stations", [])
    stack = cfg.get("stack", "Linear")
    power = cfg.get("power", 2.0)
    autocorr = cfg.get("autocorr", False)
    min_dist = cfg.get("min_distance", 1000.0)
    daily_stacks = cfg.get("daily_stacks", False)
    overlap = cfg.get("overlap", 75.0)
    workers = cfg.get("workers", None)
    rotate = cfg.get("rotate", False)
    rotate_daily = cfg.get("rotate_daily", False)

    print(f"\nCross-correlating and stacking ANT matrices")
    print(f"  Input     : {input_path}")
    print(f"  Output    : {output_path}")
    print(f"  Channels  : {channels}")
    print(f"  Stations  : {stations or '(all)'}")
    print(f"  Stack     : {stack}"
          + (f"  (power={power})" if stack in ("PWS", "nrooth") else ""))
    print(f"  Autocorr  : {autocorr}")
    print(f"  Max dist  : {min_dist} km")
    print(f"  Daily stacks: {daily_stacks}"
          + (f"  (overlap={overlap}%)" if daily_stacks else ""))
    print(f"  Rotate    : {rotate}  |  Rotate daily: {rotate_daily}")

    stacker = noisestack(
        input_files_path=input_path,
        output_files_path=output_path,
        stations=stations,
        channels=channels,
        stack=stack,
        power=power,
        autocorr=autocorr,
        min_distance=min_dist,
        dailyStacks=daily_stacks,
        overlap=overlap,
        cpu_count=workers,
    )

    stacker.run_cross_stack()

    if rotate:
        print("\nRunning horizontal rotation...")
        stacker.rotate_horizontals()

    if rotate_daily:
        print("\nRunning daily horizontal rotation...")
        stacker.rotate_specific_daily()

    stacker.organize_outputs()

    print(f"\nDone. Results written under: {input_path}")


def _ant_clock():
    """
    Command-line interface for automatic clock-drift polynomials from ANT daily stacks.
    """

    import json
    from argparse import ArgumentParser, RawDescriptionHelpFormatter
    from surfquakecore.ant.clock_drift import ClockDrift, ClockDriftConfig

    def make_abs(path):
        return os.path.abspath(os.path.expanduser(path))

    DEFAULT_CONFIG = {
        "input_path": "/path/to/output/stack_daily",
        "output_path": "/path/to/output/clock",
        "channels": ["ZZ"],
        "stations": [],
        "metadata": None,
        "freqmin": 0.05,
        "freqmax": 0.2,
        "corners": 4,
        "reference": "mean",
        "ref_iterations": 1,
        "max_lag": 5.0,
        "mode": "branches",
        "vmin": None,
        "vmax": None,
        "min_cc": 0.5,
        "deg_min": 1,
        "deg_max": 4,
        "outlier_k": 3.0,
        "weighted": True,
        "plot": True
    }

    arg_parse = ArgumentParser(
        prog="ant_clock",
        description="Clock-drift polynomials from ANT daily (moving-window) stacks",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
        Overview:

            Reads the *_daily pickles written by 'ant_cross_stack' (daily_stacks: true)
            and, for every station pair:

                1. Pre-processes each window (demean, taper, band-pass and optional
                   group-velocity window vmin-vmax on both branches)
                2. Builds a reference: the mean of all windows (re-aligned and
                   re-stacked ref_iterations times) or one window chosen by index
                3. Measures the shift of every window against the reference with
                   sub-sample precision (parabolic interpolation of the CC peak)
                     mode "branches": clock = (causal - reversed acausal) / 2,
                                      cancels symmetric velocity changes
                     mode "full":     whole trace, as in ISP
                4. Keeps windows with CC >= min_cc and fits polynomials of degree
                   deg_min..deg_max, choosing the degree with the lowest BIC:
                     pass 1: all windows -> reject outliers whose residual exceeds
                             outlier_k * 1.4826 * MAD
                     pass 2: inliers only -> final polynomial
                5. Writes one pickle per pair (ISP keys + BIC/outliers), a PNG and
                   clock_summary.txt with the coefficients (ascending: c0 c1 ...)

            Shift > 0 means the window arrives late with respect to the reference.
            Pairs give the relative error between the two stations' clocks.

        JSON config keys:
            input_path     [REQUIRED] stack_daily directory
            output_path    [REQUIRED] Directory for the clock results
            channels       [OPTIONAL] Cross-components to use, e.g. ["ZZ"] ([] = all)
            stations       [OPTIONAL] Station whitelist ([] = all)
            metadata       [OPTIONAL] Inventory to read OBS skews (ISP description convention)
            freqmin/max    [OPTIONAL] Band-pass in Hz (default 0.05-0.2)
            corners        [OPTIONAL] Filter corners (default 4)
            reference      [OPTIONAL] "mean" or integer window index (default "mean")
            ref_iterations [OPTIONAL] Re-alignments of the mean reference (default 1)
            max_lag        [OPTIONAL] Maximum shift searched, s (default 5)
            mode           [OPTIONAL] "branches" or "full" (default "branches")
            vmin/vmax      [OPTIONAL] Group-velocity window in km/s (default null = whole trace)
            min_cc         [OPTIONAL] Minimum CC to use a window (default 0.5)
            deg_min/max    [OPTIONAL] Polynomial degrees tested (default 1..4)
            outlier_k      [OPTIONAL] Outlier threshold in robust sigmas, 0 = off (default 3)
            weighted       [OPTIONAL] Weight the fit by the CC (default true)
            plot           [OPTIONAL] Save a PNG per pair (default true)

        Usage Examples:

            surfquake ant_clock --generate config_clock.json
            surfquake ant_clock -c config_clock.json
        """
    )

    arg_parse.add_argument("-c", "--config", help="Path to the JSON configuration file",
                           type=str, required=False, default=None)
    arg_parse.add_argument("--generate", help="Write a template JSON config to the given path and exit",
                           type=str, required=False, default=None, metavar="OUTPUT_JSON")

    parsed_args = arg_parse.parse_args()

    if parsed_args.generate:
        out = make_abs(parsed_args.generate)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            json.dump(DEFAULT_CONFIG, fh, indent=4)
        print(f"Template config written to {out}")
        return

    if not parsed_args.config:
        arg_parse.error("argument -c/--config is required (or use --generate to create a template)")

    config_path = make_abs(parsed_args.config)
    with open(config_path) as fh:
        cfg = json.load(fh)

    for key in ("input_path", "output_path"):
        if key not in cfg:
            raise KeyError(f"Required key '{key}' missing from config {config_path}")

    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        print(f"Warning: unknown config keys ignored: {sorted(unknown)}")

    print("Input Configuration")
    print(json.dumps(cfg, indent=4))

    params = {k: cfg.get(k, DEFAULT_CONFIG[k]) for k in DEFAULT_CONFIG
              if k not in ("input_path", "output_path", "channels", "stations", "metadata")}
    clock_cfg = ClockDriftConfig(**params)

    inventory = None
    if cfg.get("metadata"):
        from obspy import read_inventory
        inventory = read_inventory(make_abs(cfg["metadata"]))

    ClockDrift(clock_cfg, inventory=inventory).run(
        make_abs(cfg["input_path"]), make_abs(cfg["output_path"]),
        channels=cfg.get("channels") or None, stations=cfg.get("stations") or None)


def _cwt_aftan():
    """
    CLI for CWT-based Frequency-Time ANalysis.
    Measures surface-wave group and phase velocity dispersion
    from EGFs (H5 crossstack output) or causal seismograms (SAC).
    Uses Complex Morlet CWT instead of Gaussian narrow-band filters.
    """
    import numpy as np
    from surfquakecore.ant.cwt_aftan import plot_cwt_ftan, cwt_ftan, write_phase_autoselected

    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} cwt_aftan",
        description="CWT-based Frequency-Time ANalysis of surface-wave dispersion.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog="""
Overview:
  CWT-AFTAN measures surface-wave group and phase velocity dispersion
  curves from Empirical Green's Functions (EGFs) produced by ant_cross_stack,
  or from earthquake seismograms (H5 or SAC format).

  Uses Complex Morlet wavelets (Morlet Wavelet) or Gaussian narrow-band filters (AFTAN),
  to estimate group velocity. Optionally applies a phase-match filter before processing to isolate the
  different modes. Then, it estimates phase velocity from the instantaneous phase
  along the group-velocity ridge.

  After ridge extraction, an AFTAN-style jump correction is applied:
  a cubic polynomial is fitted to log(U) vs log(T), and periods whose
  normalised residual exceeds --tresh are flagged as jumps. Short jump
  segments (≤ --npoints periods) are repaired by spline interpolation;
  longer ones are set to NaN.

  For H5 EGFs the inter-station distance and geometry are read automatically
  from the tr.stats.geodetic. For SAC files the distance is read from tr.stats.sac.dist.

  Output per pair:
    <pair>.grp.disp  — group velocity table: period, U, power [dB]
    <pair>.phv_auto.disp — phase velocity automatically selected: period, k, c [km/s]
    <pair>.pdf       — Time -Frequency map + dispersion curves (if --plot)

Usage Examples:
  # Process all H5 EGFs in a folder, fold branch, group velocity only:
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --pattern *.h5  --plot (H5 extension is the default search of files)

  # With reference model (guides ridge picking + enables phase velocity):
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --tmin 5 --tmax 80 --vmin 2.0 --vmax 5.0 --ref ak135_earth --plot

  # With phase-match filter + reference (best mode isolation):
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --tmin 5 --tmax 80 --vmin 2.0 --vmax 5.0 --ref ak135_earth --use_pmf --filter_param 15.0 --plot

  # Causal branch only, tight period band:
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --tmin 10 --tmax 40 --branch causal --plot

  # Single SAC file (causal seismogram):
  surfquake cwt_aftan -i ./event.SAC -o ./cwt_out/ --plot

  # Ocean path — use ocean reference model:
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --ref ak135_ocean_deep --wave rayleigh --plot

  # AFTAN original filter bank (preserves all FORTRAN tricks):
  surfquake cwt_aftan -i ./stack/ -o ./cwt_out/ --wavelet aftan --ffact 1.0 --ref ak135_earth --plot

  # Side-by-side comparison: run twice, change only --wavelet and specific parameters
  surfquake cwt_aftan -i ./data/ -o ./output/ --tmin 6 --tmax 28 --vmin 2.0 --vmax 5.0 --plot --ref_tolerance_kms 1.0 --min_db -10.0 --wavelet morlet --num_ridges 1
  surfquake cwt_aftan -i ./data/ -o ./output/ --tmin 6 --tmax 28 --vmin 2.0 --vmax 5.0 --plot --ref_tolerance_kms 1.0 --min_db -10.0 --wavelet aftan --ffact 0.20

Key Arguments:
  -i  --input            [REQUIRED] Input folder (H5 batch) or single file
  -o  --output           [REQUIRED] Output folder for tables and plots
  --tmin                 [OPTIONAL] Minimum period [s]                (default: 5.0)
  --tmax                 [OPTIONAL] Maximum period [s]                (default: 150.0)
  --vmin                 [OPTIONAL] Min group velocity [km/s]         (default: 2.0)
  --vmax                 [OPTIONAL] Max group velocity [km/s]         (default: 5.0)
  --nf                   [OPTIONAL] Number of log-spaced frequencies  (default: 100)
  --w                    [OPTIONAL] Morlet wavelet cycles             (default: 6.0)
  --ffact                [OPTIONAL] AFTAN filter width factor         (default: 0.2)
  --wavelet              [OPTIONAL] Filter bank                       (default: Complex Morlet CWT)
  --branch               [OPTIONAL] EGF branch: fold|causal|acausal   (default: fold)
  --pattern              [OPTIONAL] Glob pattern for batch mode       (default: *.h5)
  --min_db               [OPTIONAL] dB floor for display/ridge        (default: -25.0)
  --min_dist_kms         [OPTIONAL] Min ridge separation [km/s]       (default: 0.5)
  --ref_tolerance_kms    [OPTIONAL] Max dist from ref for acceptance  (default: 0.5)
  --num_ridges           [OPTIONAL] Number of ridges to extract       (default: 3)
  --tresh                [OPTIONAL] Jump detection threshold          (default: 3.0)
  --npoints              [OPTIONAL] Max correctable jump length       (default: 5)
  --use_pmf              [OPTIONAL] Apply phase-match filter          (needs --ref)
  --use_filter           [OPTIONAL] Apply bandpass filter [tmax,tmin] (default: false)
  --filter_param         [OPTIONAL] PMF Gaussian window width [s]     (default: 15.0)
  --n_branches           [OPTIONAL] 2pi cycle branches for phase vel  (default: 10)
  --ref                  [OPTIONAL] Reference model name or CSV path
  --wave                 [OPTIONAL] rayleigh|love                     (default: rayleigh)
  --plot                 [OPTIONAL] Save Frequency-Time map + dispersion curves in a PDF file for each pair
  --force_dist_km        [OPTIONAL] Override inter-station distance [km]
  --source_type          [OPTIONAL] egf|earthquake                    (default: egf)
  --origin_time          [OPTIONAL] Earthquake origin time (default: from the header)

Parameter guide:
  --w              Morlet wavelet cycles. Lower (5-6) = better time resolution.
                   Higher (8-16) = better frequency resolution. Default adn recommended 6.
  --tresh          Jump detection threshold. Lower = more aggressive correction.
                   Default 3.0 for CWT (noisier than AFTAN's 10.0).
  --npoints        Max periods in a correctable jump. Longer segments → NaN.
  --ref_tolerance  Only accept ridge peaks within this distance of reference.
                   Increase to 1.0 for noisy data, decrease to 0.3 for clean.
  --filter_param   PMF Gaussian window width [s]. Controls mode isolation width.
                   Larger = broader window, less strict isolation.

  Built-in models are loaded with --ref. Available shorthand names include:

    ak135_earth
    ak135_earth_first
    ak135_ocean_deep
    ak135_ocean_deep_first
    ak135_ocean_intermediate
    ak135_ocean_intermediate_first
    ak135_ocean_shallow
    ak135_ocean_shallow_first

  Defaults:
    --ref ak135_earth fundamental mode dispersion from ak135f.
    --wave rayleigh uses Rayleigh phase/group columns.
    --wave love uses Love phase/group columns.

  Users may also pass a full path to a custom CSV/TXT file with columns comma separated:

    period,phase_velocity_rayleigh,phase_velocity_love,group_velocity_rayleigh,group_velocity_love
    1.0,3.1425,3.2721,1.6231,3.0846
    1.1,3.3333,3.2941,2.6703,3.0435
    1.2,3.3896,3.3214,2.8773,2.9913

Source type / pi-over-four convention:
  --source_type egf
      Use for empirical Green's functions, ambient-noise correlations,
      earthquake-coda cross-correlations, and station-station interferometry.

  --source_type earthquake
      Use for ordinary event-to-station earthquake seismograms. The record is NOT
      folded (--branch is ignored): it is cut at the origin time, so group times are
      counted from the origin. The origin time is read from tr.stats.geodetic['otime']
      (H5 written by surfquake), from the SAC header 'o', or given with --origin_time.
      The distance is the epicentral distance (geodetic / SAC dist).
      Phase velocity from a single event record also contains the unknown source
      phase, so the selected 2pi branch mostly follows the reference: trust the group
      velocity, use the phase velocity with care.

Reference:

  Torrence & Compo (1998). A Practical Guide to Wavelet Analysis. BAMS 79(1), 61-78.

  Levshin & Ritzwoller (2001). Automated Detection, Extraction and Measurement
  of Regional Surface Waves. Pure and Applied Geophysics.

  Bensen et al. (2007). Processing seismic ambient noise data to obtain reliable broad-band surface wave dispersion 
  measurements. Geophys. J. Int. 169, 1239-1260.

Documentation:
  https://projectisp.github.io/surfquaketutorial.github.io/
"""
    )

    arg_parse.add_argument("-i", "--input", required=True, type=str,
                           help="Input: folder of H5 or SAC files wuth EGFs or path to a single waveform file")
    arg_parse.add_argument("-o", "--output", required=True, type=str,
                           help="Output folder for dispersion tables and plots")
    arg_parse.add_argument("--tmin", type=float, default=5.0, help="Min period [s]")
    arg_parse.add_argument("--tmax", type=float, default=150.0, help="Max period [s]")
    arg_parse.add_argument("--vmin", type=float, default=2.0, help="Min group velocity [km/s]")
    arg_parse.add_argument("--vmax", type=float, default=5.0, help="Max group velocity [km/s]")
    arg_parse.add_argument("--nf", type=int, default=100, help="Number of log-spaced frequencies")
    arg_parse.add_argument("--w", type=float, default=6.0, help="Morlet wavelet cycles")
    arg_parse.add_argument("--wavelet", type=str, default="morlet", choices=["morlet", "aftan"],
                           help="Filter bank: 'morlet' (default) = Complex Morlet CWT; "
                                "'aftan' = original FORTRAN ratio-based Gaussian filter bank.")
    arg_parse.add_argument("--ffact", type=float, default=0.20,
                           help="AFTAN filter width factor α=ffact·20·√(Δ/1000). "
                                "Only used with --wavelet aftan. Default: 1.0.")
    arg_parse.add_argument("--branch", type=str, default="fold",
                           choices=["fold", "causal", "acausal"],
                           help="EGF branch to analyse (ignored for SAC)")
    arg_parse.add_argument("--pattern", type=str, default="*.h5",
                           help="Glob pattern for batch folder mode (default: *.h5)")
    arg_parse.add_argument("--min_db", type=float, default=-25.0, help="dB floor for display and ridge detection")
    arg_parse.add_argument("--min_dist_kms", type=float, default=0.5,
                           help="Min separation between ridge candidates [km/s]")
    arg_parse.add_argument("--ref_tolerance_kms", type=float, default=0.5,
                           help="Max distance from reference for ridge acceptance [km/s]")
    arg_parse.add_argument("--num_ridges", type=int, default=3, help="Number of ridges to extract")
    arg_parse.add_argument("--tresh", type=float, default=3.0, help="Jump detection threshold (default: 3.0)")
    arg_parse.add_argument("--npoints", type=int, default=5, help="Max correctable jump length in period bins")
    arg_parse.add_argument("--use_pmf", action="store_true",
                           help="Apply phase-match filter before CWT (requires --ref)")
    arg_parse.add_argument("--use_filter", action="store_true",
                           help="if apply a bandpass filter zero-phase [tmax,tmin]")
    arg_parse.add_argument("--filter_param", type=float, default=15.0, help="PMF Gaussian window width [s]")
    arg_parse.add_argument("--n_branches", type=int, default=10, help="Number of 2pi cycle branches for phase velocity")
    arg_parse.add_argument("--ref", type=str, default=None,
                           help="Reference model name (e.g. ak135_earth) or full CSV model path. "
                                "Guides ridge picking and enables phase velocity output.")
    arg_parse.add_argument("--wave", type=str, default="rayleigh",
                           choices=["rayleigh", "love"],
                           help="Wave type for reference curve (default: rayleigh)")
    arg_parse.add_argument("--plot", action="store_true",
                           help="Save Frequency-Time map + dispersion curves in a PDF file for each pair")
    arg_parse.add_argument("--force_dist_km", type=float, default=None,
                           help="Override inter-station distance [km]")
    arg_parse.add_argument(
        "--source_type",
        type=str,
        default="egf",
        choices=["egf", "earthquake"],
        help=(
            "Phase convention for the input waveform. "
            "'egf' = empirical Green's function / ambient-noise or earthquake-coda "
            "cross-correlation, uses piover4=-1. "
            "'earthquake' = ordinary event-to-station seismogram "
            "Default: egf."
        )
    )

    arg_parse.add_argument("--origin_time", type=str, default=None,
                           help="Earthquake origin time (e.g. 2011-03-11T05:46:24). Default: "
                                "tr.stats.geodetic['otime'] (H5) or the SAC header 'o'")

    parsed = arg_parse.parse_args()
    input_path = make_abs(parsed.input)
    output_path = make_abs(parsed.output)
    os.makedirs(output_path, exist_ok=True)
    if parsed.source_type == "earthquake" and parsed.branch != "fold":
        print("[CWT-AFTAN] --branch is ignored for --source_type earthquake")

    # ------------------------------------------------------------------ #
    # Load reference model if requested                                   #
    # ------------------------------------------------------------------ #
    pmf_ref_periods = None
    pmf_ref_vel = None
    ref_group_vel = None
    ref_group_per = None

    # ------------------------------------------------------------------ #
    # Phase convention                                                    #
    # ------------------------------------------------------------------ #
    if parsed.source_type == "egf":
        piover4 = -1.0
    elif parsed.source_type == "earthquake":
        piover4 = +1.0
    else:
        raise ValueError(f"Invalid source_type: {parsed.source_type}")

    print(f"[CWT-AFTAN] Source type: {parsed.source_type}  piover4={piover4:+.1f}")

    if parsed.ref:
        try:
            from surfquakecore.ant.ant_refs import ref_for_aftan
            ref_data = ref_for_aftan(parsed.ref, wave=parsed.wave,
                                     tmin=parsed.tmin, tmax=parsed.tmax)
            pmf_ref_periods = ref_data['phprper']
            pmf_ref_vel = ref_data['phprvel']
            ref_group_vel = ref_data['pred'][:, 1]
            ref_group_per = ref_data['pred'][:, 0]
            print(f"[CWT-AFTAN] Reference model '{parsed.ref}' loaded  "
                  f"({parsed.wave}, {len(pmf_ref_periods)} points, "
                  f"T={pmf_ref_periods[0]:.1f}–{pmf_ref_periods[-1]:.1f} s)")
        except Exception as exc:
            print(f"[CWT-AFTAN][WARN] Could not load reference '{parsed.ref}': {exc}")
            print("[CWT-AFTAN][WARN] Continuing without reference (group velocity only).")

    use_pmf = parsed.use_pmf and (pmf_ref_periods is not None)

    common_kw = dict(
        vmin=parsed.vmin,
        vmax=parsed.vmax,
        tmin=parsed.tmin,
        tmax=parsed.tmax,
        w=parsed.w,
        nf=parsed.nf,
        min_db=parsed.min_db,
        min_dist_kms=parsed.min_dist_kms,
        ref_tolerance_kms=parsed.ref_tolerance_kms,
        num_ridges=parsed.num_ridges,
        branch=parsed.branch,
        use_pmf=use_pmf,
        use_filter=parsed.use_filter,
        pmf_ref_periods=pmf_ref_periods,
        pmf_ref_vel=pmf_ref_vel,
        pmf_ref_grvel=ref_group_vel,
        filter_parameter=parsed.filter_param,
        n_branches=parsed.n_branches,
        tresh=parsed.tresh,
        npoints=parsed.npoints,
        force_dist_km=parsed.force_dist_km,
        wavelet_type=parsed.wavelet,
        ffact=parsed.ffact,
        piover4=piover4,
        source_type=parsed.source_type,
        origin_time=parsed.origin_time)

    # ------------------------------------------------------------------ #
    # Collect files: folder → batch, file → single                        #
    # ------------------------------------------------------------------ #
    import glob

    if parsed.plot:
        import matplotlib
        import matplotlib.pyplot as plt
        matplotlib.use("Agg")

    if os.path.isdir(input_path):
        files = sorted(glob.glob(os.path.join(input_path, parsed.pattern)))
        if not files:
            print(f"[CWT-AFTAN] No files matching '{parsed.pattern}' found in {input_path}")
            return
        print(f"[CWT-AFTAN] Found {len(files)} file(s) matching '{parsed.pattern}'")
    else:
        if not os.path.isfile(input_path):
            print(f"[CWT-AFTAN] Input not found: {input_path}")
            return
        files = [input_path]

    # ------------------------------------------------------------------ #
    # Process each file                                                    #
    # ------------------------------------------------------------------ #
    n_ok = n_skip = 0

    for filepath in files:
        basename = os.path.splitext(os.path.basename(filepath))[0]
        try:
            result = cwt_ftan(filepath, **common_kw)

            delta = result['delta']
            per = result['per_axis']
            gv = result['group_vel']
            pv_arr = result['phase_vel_array']
            k_vals = result['k_values']
            branch_used = result.get('branch', parsed.branch)

            # ---- write group velocity table ----
            out_grp = os.path.join(output_path, basename + ".grp.disp")
            header_grp = (
                f"# CWT-AFTAN group velocity  file={basename}  delta={delta:.3f} km  "
                f"branch={branch_used}\n"
                f"# {'Period_s':>10} {'GroupVel_kms':>14} {'Power_dB':>10}\n"
            )
            rows_grp = []
            for j in range(len(per)):
                if np.isfinite(gv[0, j]):
                    rows_grp.append(
                        f"  {per[j]:>10.4f} {gv[0, j]:>14.4f} "
                        f"{result['peak_db'][0, j]:>10.2f}"
                    )
            with open(out_grp, "w") as fh:
                fh.write(header_grp)
                fh.write("\n".join(rows_grp) + "\n")

            # ---- write phase velocity branches table ----
            out_phv = os.path.join(output_path, basename + ".phv.disp")
            header_phv = (
                f"# CWT-AFTAN phase velocity branches  file={basename}  "
                f"delta={delta:.3f} km  branch={branch_used}\n"
                f"# {'Period_s':>10} {'k':>5} {'PhaseVel_kms':>14}\n"
            )
            rows_phv = []
            for j in range(len(per)):
                for ki, k in enumerate(k_vals):
                    v = pv_arr[ki, j]
                    if np.isfinite(v) and parsed.vmin * 0.5 < v < parsed.vmax * 2.5:
                        rows_phv.append(
                            f"  {per[j]:>10.4f} {int(k):>5} {v:>14.4f}")

            with open(out_phv, "w") as fh:
                fh.write(header_phv)
                fh.write("\n".join(rows_phv) + "\n")

            # ---- write automatically selected phase velocity (only the chosen branch) ----
            out_auto = os.path.join(output_path, basename + ".phv_auto.disp")
            n_auto = write_phase_autoselected(result, out_auto, basename=basename)
            if n_auto == 0:
                print(f"[WARN] {basename}: no phase velocity selected automatically "
                      f"(header only in {out_auto})")

            print(f"[OK]  {basename}  Δ={delta:.1f} km  "
                  f"nper={int(np.isfinite(gv[0]).sum())}  "
                  f"→ {out_grp}")

            # ---- optionally save plot ----
            if parsed.plot:
                fig = plot_cwt_ftan(result, show=False,
                                    title=f"{basename}  Δ={delta:.1f} km  branch={branch_used}",
                                    ref_periods=ref_group_per,
                                    ref_group_vel=ref_group_vel,
                                    ref_phase_vel=pmf_ref_vel)

                if fig is not None:
                    png_path = os.path.join(output_path, basename + ".pdf")
                    fig.savefig(png_path, dpi=150, bbox_inches="tight")
                    plt.close(fig)

            n_ok += 1

        except Exception as exc:
            import traceback as _tb
            print(f"[ERROR] {basename}: {exc}")
            _tb.print_exc()
            n_skip += 1

    print(f"\n[CWT-AFTAN] Done.  Processed: {n_ok}  Skipped/failed: {n_skip}")
    print(f"[CWT-AFTAN] Output in: {output_path}")



# ====================================================================== #
# Receiver functions (ported from ISP / Rfun)                             #
# ====================================================================== #

def _rf_json_command(prog, description, epilog, default_config, required_keys, extra_args=None):
    """
    Shared -c/--config and --generate handling of the receiver-function commands (as in ANT).

    Returns (cfg, parsed_args) or (None, parsed_args) when a template was written.
    """
    import json

    arg_parse = ArgumentParser(prog=prog, description=description,
                               formatter_class=RawDescriptionHelpFormatter, epilog=epilog)
    arg_parse.add_argument("-c", "--config", help="Path to the JSON configuration file",
                           type=str, required=False, default=None)
    arg_parse.add_argument("--generate", help="Write a template JSON config to the given path and exit",
                           type=str, required=False, default=None, metavar="OUTPUT_JSON")
    for args, kwargs in (extra_args or []):
        arg_parse.add_argument(*args, **kwargs)
    parsed_args = arg_parse.parse_args()

    if parsed_args.generate:
        out = os.path.abspath(os.path.expanduser(parsed_args.generate))
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as fh:
            json.dump(default_config, fh, indent=4)
        print(f"Template config written to {out}")
        return None, parsed_args

    if not parsed_args.config:
        arg_parse.error("argument -c/--config is required (or use --generate to create a template)")

    config_path = os.path.abspath(os.path.expanduser(parsed_args.config))
    with open(config_path) as fh:
        cfg = json.load(fh)
    for key in required_keys:
        if key not in cfg:
            raise KeyError(f"Required key '{key}' missing from config {config_path}")
    print("Input Configuration")
    print(json.dumps(cfg, indent=4))
    return cfg, parsed_args


def _rf_cut():
    """
    Command-line interface for cutting teleseismic event windows for receiver functions.
    """
    from surfquakecore.receiver_functions.cut import DEFAULT_CUT_CONFIG, RFCutter

    cfg, _ = _rf_json_command(
        prog="rf_cut",
        description="Cut 3-component teleseismic event windows for receiver-function analysis",
        default_config=DEFAULT_CUT_CONFIG,
        required_keys=("data", "inventory_file", "output_file"),
        epilog="""
        Overview:

            Stage 1 of the receiver-function workflow (rf_cut -> rf_compute -> rf_plot / rf_hk / rf_ccp).

            For every event of the catalog and every inventory station inside the distance range:

                1. The P (or S) arrival, incidence angle and ray parameter are computed with TauP
                2. The data around the arrival are read from the SurfQuake project
                   (windows crossing midnight are handled)
                3. Gaps and incomplete windows are rejected
                4. Instrument response is removed (optional)
                5. Components 1/2, X/Y ... are rotated to Z/N/E with the inventory orientation
                6. Optional resampling
                7. SNR on Z (RMS after the arrival / RMS of a pre-arrival noise window)
                8. The Z, N, E window is written to an HDF5 file, one group per NET.STA and one
                   dataset per event (named by origin time, e.g. 20230115T103012)

            Running again on the same output file replaces the records cut again and keeps the rest.

        JSON config keys:
            data                   [REQUIRED] SurfQuake project file (.pkl) or folder of waveform files
            inventory_file         [REQUIRED] StationXML (stations, response, orientation)
            output_file            [REQUIRED] Output HDF5 file (e.g. rf_events.h5)
            catalog_file           [OPTIONAL] QuakeML catalog (e.g. from buildcatalog)
            fdsn                   [OPTIONAL] If no catalog_file: {"client": "IRIS", "starttime", "endtime",
                                              "min_magnitude"}; the catalog downloaded is saved next to output_file
            networks, stations     [OPTIONAL] Filters, comma-separated with wildcards (default: "*")
            channel_priority       [OPTIONAL] Band codes tried in order (default: HH, BH, EH, SH, HN)
            phase                  [OPTIONAL] P or S (default: P; S receiver functions are experimental)
            earth_model            [OPTIONAL] TauP model name (iasp91, ak135, prem ...), a shipped model
                                              (crust1_ak135) or a .tvel/.nd file (default: iasp91)
            min/max_distance       [OPTIONAL] Epicentral distance range in degrees (default: 30-90)
            min/max_magnitude      [OPTIONAL] Magnitude range (default: 5.5-10)
            min/max_depth          [OPTIONAL] Event depth range in km (default: 0-800)
            time_before/after      [OPTIONAL] Seconds before/after the arrival (default: 30 / 90)
            noise_window           [OPTIONAL] Length of the noise window in s (default: 60)
            noise_gap_before_phase [OPTIONAL] Seconds between the end of the noise window and the arrival (default: 10)
            snr_signal_window      [OPTIONAL] Seconds after the arrival used for the signal RMS (default: 20)
            snr_freqmin/freqmax    [OPTIONAL] Band-pass (Hz) applied to Z only for the SNR (default: 0.05-2)
            min_snr                [OPTIONAL] Minimum SNR (default: 2)
            remove_response        [OPTIONAL] true/false (default: true)
            units                  [OPTIONAL] VEL, DISP or ACC (default: VEL)
            pre_filt               [OPTIONAL] Response pre-filter [f1, f2, f3, f4] in Hz
                                              (default null: [0.005, 0.01, 0.8*Nyquist, 0.9*Nyquist])
            water_level            [OPTIONAL] Response water level in dB (default: 60)
            sampling_rate          [OPTIONAL] Resample to this rate in Hz (default: null, keep)

        Documentation:
            https://projectisp.github.io/surfquaketutorial.github.io/

        Usage Examples:

            # Generate a template config file to fill in
            surfquake rf_cut --generate config_rf_cut.json

            # Run with a filled config
            surfquake rf_cut -c config_rf_cut.json
        """)
    if cfg is None:
        return
    RFCutter(cfg).run()


def _rf_compute():
    """
    Command-line interface for computing receiver functions from the rf_cut event file.
    """
    from surfquakecore.receiver_functions.rf_core import DEFAULT_COMPUTE_CONFIG, RFComputer

    cfg, _ = _rf_json_command(
        prog="rf_compute",
        description="Compute receiver functions with automatic quality control",
        default_config=DEFAULT_COMPUTE_CONFIG,
        required_keys=("input_file", "output_file"),
        epilog="""
        Overview:

            Stage 2 of the receiver-function workflow. For every record of the rf_cut file:

                1. Rotation to ZRT or LQT (back-azimuth and TauP incidence angle)
                2. Demean, Hann taper and optional band-pass of all components
                3. Deconvolution of each requested component by the source component
                   (Z or L for P receiver functions): iterative time domain (Ligorria & Ammon, 1999)
                   or water level (Langston, 1979)
                4. Automatic quality control of the main (R / Q) receiver function
                5. Optional manual reject list
                6. Output HDF5 with every receiver function, its metrics and an 'accepted' flag;
                   rejected ones are kept (flag false) so they can be inspected

            Record-section figures are written to <output folder>/rf_figures unless plot is false.
            Signs: the direct P is positive on R and on Q.

        Gaussian width:
            gauss is the standard deviation, in Hz, of exp(-0.5 ((f - w0) / gauss)^2).
            The classic "a" parameter (rad/s) is gauss = a / (sqrt(2) pi): a = 2.5 -> gauss = 0.56 Hz.

        JSON config keys:
            input_file       [REQUIRED] HDF5 written by rf_cut
            output_file      [REQUIRED] Output HDF5 (e.g. rfs.h5)
            stations         [OPTIONAL] List of NET.STA (wildcards allowed); [] = all
            rotation         [OPTIONAL] ZRT or LQT (default: ZRT)
            components       [OPTIONAL] Components to deconvolve, the first is the main one
                                        (default null: ["R","T"] for ZRT, ["Q","T"] for LQT)
            method           [OPTIONAL] iterative or waterlevel (default: iterative)
            gauss            [OPTIONAL] Gaussian width in Hz (default: 1.0)
            w0               [OPTIONAL] Centre of the Gaussian in Hz (default: 0)
            time_shift       [OPTIONAL] Seconds of receiver function before the direct P (default: 5)
            water_level      [OPTIONAL] Water level, fraction of max source power (default: 0.01)
            max_iterations   [OPTIONAL] Iterative method: maximum spikes (default: 400)
            min_error_change [OPTIONAL] Iterative method: stop when the misfit improves less than this % (default: 0.001)
            normalize        [OPTIONAL] max (each RF to 1, as ISP), source (relative to the direct wave on Z/L,
                                        keeps the R/T amplitudes) or none (default: max)
            taper            [OPTIONAL] Hann taper fraction (default: 0.05)
            prefilter        [OPTIONAL] {"freqmin", "freqmax", "corners"} band-pass before deconvolution
                                        (default: off)
            qc               [OPTIONAL] Automatic quality control:
                               min_snr        minimum SNR of rf_cut (default: 2)
                               check_p_peak   direct P must be positive (ZRT only, default: true)
                               p_peak_window  |t| (s) where the direct P is searched (default: 2)
                               max_later_amp  max |RF| after p_peak_window / direct P (ZRT only, default: 1.0,
                                              null disables it)
                               min_fit        iterative method: minimum fit in % (default: 50, null disables it)
            reject_file      [OPTIONAL] Text file of manual rejections, one per line ('#' comments):
                                 NET.STA EVENT_ID   one receiver function
                                 NET.STA            the whole station
                                 EVENT_ID           that event at every station
            plot             [OPTIONAL] Record-section figures (default: true)
            plot_dir         [OPTIONAL] Folder of the figures (default: <output folder>/rf_figures)
            save_individual  [OPTIONAL] Also write every accepted receiver function as individual H5 files,
                                        one per component, readable by quick / processing (default: true)
            save_individual_dir [OPTIONAL] Folder of those files (default: <output folder>/rfs_individual),
                                        one subfolder per station: NET.STA/NET.STA.LOC.CHA.EVENT_ID.h5
                                        (CHA = band code + R/T or Q/T). starttime = P arrival - time_shift;
                                        header stats.geodetic as written by processing (event, distance,
                                        az, baz, incidence and the P arrival). Files of previous runs in the
                                        processed station folders are replaced.

        Usage Examples:

            surfquake rf_compute --generate config_rf_compute.json
            surfquake rf_compute -c config_rf_compute.json
        """)
    if cfg is None:
        return
    RFComputer(cfg).run()


def _rf_plot():
    """
    Command-line interface for receiver-function record sections and stacks.
    """
    from surfquakecore.receiver_functions.rf_plot import DEFAULT_PLOT_CONFIG, plot_from_config

    cfg, _ = _rf_json_command(
        prog="rf_plot",
        description="Record sections and back-azimuth / distance stacks of receiver functions",
        default_config=DEFAULT_PLOT_CONFIG,
        required_keys=("input_file", "output_dir"),
        epilog="""
        Overview:

            One figure per station from the rf_compute file:
                - every receiver function (main component and transverse), sorted by back-azimuth or
                  distance; rejected ones are drawn in grey
                - stacks of the accepted ones in back-azimuth or distance bins, plus the full stack,
                  optionally Ps-moveout corrected to a reference slowness

            Use it to review the automatic QC and to fill the reject_file of rf_compute.

        JSON config keys:
            input_file     [REQUIRED] HDF5 written by rf_compute
            output_dir     [REQUIRED] Folder of the figures
            stations       [OPTIONAL] List of NET.STA (wildcards allowed); [] = all
            sort_by        [OPTIONAL] baz or distance (default: baz)
            bin_size       [OPTIONAL] Bin width in deg; 0 = no binning (default: 10)
            overlap        [OPTIONAL] Each bin is widened by this many degrees at both sides (default: 0)
            moveout        [OPTIONAL] Ps moveout correction before stacking (default: true)
            ref_slowness   [OPTIONAL] Reference slowness in s/deg (default: 6.4)
            vp, vpvs       [OPTIONAL] Velocity model of the moveout correction (default: 6.3, 1.73)
            tmin, tmax     [OPTIONAL] Time limits in s (default: -5, 30)
            show_rejected  [OPTIONAL] Draw rejected receiver functions in grey (default: true)
            scale          [OPTIONAL] Amplitude scale of the wiggles (default: 1)
            format         [OPTIONAL] png, pdf, svg ... (default: png)
            show           [OPTIONAL] Open the figures interactively (default: false)

        Usage Examples:

            surfquake rf_plot --generate config_rf_plot.json
            surfquake rf_plot -c config_rf_plot.json
        """)
    if cfg is None:
        return
    plot_from_config(cfg)


def _rf_hk():
    """
    Command-line interface for H-k stacking of receiver functions.
    """
    from surfquakecore.receiver_functions.hk import DEFAULT_HK_CONFIG, HKRunner

    cfg, _ = _rf_json_command(
        prog="rf_hk",
        description="H-k stacking: crustal thickness and Vp/Vs per station",
        default_config=DEFAULT_HK_CONFIG,
        required_keys=("input_file", "output_dir"),
        epilog="""
        Overview:

            Grid search of crustal thickness H and Vp/Vs (k) per station (Zhu & Kanamori, 2000), with
            optional semblance weighting (Eaton et al., 2006), on the accepted P receiver functions:

                s(H, k) = w1 S1 r(t_Ps) + w2 S2 r(t_PpPs) - w3 S3 r(t_PpSs+PsPs)

            Uncertainty: the ISP error region (max - std/sqrt(N) contour) and a bootstrap over the
            receiver functions (standard deviation of H and k).

            Output in output_dir:
                hk_results.csv     station, lon, lat, n_rfs, H, H_min, H_max, k, k_min, k_max, H_std, k_std, vp
                hk_<NET.STA>.npz   H-k surface and bootstrap values
                hk_<NET.STA>.png   receiver functions with predicted phases + H-k surface
                hk_map.png         map of H at the stations

        JSON config keys:
            input_file           [REQUIRED] HDF5 written by rf_compute (P receiver functions)
            output_dir           [REQUIRED] Output folder
            stations             [OPTIONAL] List of NET.STA (wildcards allowed); [] = all
            vp                   [OPTIONAL] Average crustal Vp in km/s (default: 6.3)
            H_range, k_range     [OPTIONAL] Search ranges (default: [20, 60] km, [1.6, 1.9])
            H_points, k_points   [OPTIONAL] Grid points (default: 200, 200)
            weights              [OPTIONAL] w1, w2, w3 (default: [0.5, 0.25, 0.25])
            semblance_weighting  [OPTIONAL] true/false (default: true)
            n_bootstrap          [OPTIONAL] Bootstrap resamples, 0 = none (default: 200)
            min_rfs              [OPTIONAL] Minimum accepted receiver functions per station (default: 3)
            plot, map            [OPTIONAL] Station figures and map (default: true)

        Usage Examples:

            surfquake rf_hk --generate config_rf_hk.json
            surfquake rf_hk -c config_rf_hk.json
        """)
    if cfg is None:
        return
    HKRunner(cfg).run()


def _rf_ccp():
    """
    Command-line interface for common conversion point stacking of receiver functions.
    """
    from surfquakecore.receiver_functions.ccp import DEFAULT_CCP_CONFIG, CCPRunner

    cfg, parsed_args = _rf_json_command(
        prog="rf_ccp",
        description="Common conversion point (CCP) stacking and cross-sections",
        default_config=DEFAULT_CCP_CONFIG,
        required_keys=("input_file", "output_file"),
        extra_args=[(("--plot_only",), {"action": "store_true",
                                         "help": "Do not recompute: plot the profiles and slices of an "
                                                 "existing output_file"})],
        epilog="""
        Overview:

            Each accepted P receiver function is mapped to depth along its Ps ray in a 1D earth model
            (Ps-P delay and horizontal offset of the converted S leg). The amplitude at each depth is
            spread over the grid nodes inside the Fresnel zone of radius sqrt(z * Vs * T) around the
            conversion point, and averaged ('mean') or Gaussian-weighted ('weighted mean').

            Output: an HDF5 volume (stack, hits, lon, lat, depth; depth in km below sea level) and,
            in <output folder>/ccp_figures, the vertical profiles and depth slices requested
            (profiles are also saved as .npz).

            With --plot_only the volume is not recomputed (change profiles / slices and re-plot).

        JSON config keys:
            input_file      [REQUIRED] HDF5 written by rf_compute (P receiver functions)
            output_file     [REQUIRED] Output HDF5 volume (e.g. ccp_stack.h5)
            stations        [OPTIONAL] List of NET.STA (wildcards allowed); [] = all
            earth_model     [OPTIONAL] TauP model name, shipped model (crust1_ak135) or .tvel/.nd file (default: iasp91)
            region          [OPTIONAL] [lon_min, lon_max, lat_min, lat_max]; null = stations + margin_deg
            margin_deg      [OPTIONAL] Margin around the stations when region is null (default: 0.5)
            dlon, dlat      [OPTIONAL] Grid spacing in degrees (default: 0.05)
            dz              [OPTIONAL] Depth step in km (default: 1)
            max_depth       [OPTIONAL] Maximum depth in km (default: 100)
            stacking        [OPTIONAL] mean or weighted mean (default: weighted mean)
            fresnel_period  [OPTIONAL] Period T (s) of the Fresnel radius (default: 1)
            min_hits        [OPTIONAL] Blank nodes with fewer contributing rays (default: 1)
            profiles        [OPTIONAL] List of {"name", "start": [lon, lat], "end": [lon, lat], "npts"}
            depth_slices    [OPTIONAL] Depths (km) of map slices
            plot            [OPTIONAL] true/false (default: true)

        Usage Examples:

            surfquake rf_ccp --generate config_rf_ccp.json
            surfquake rf_ccp -c config_rf_ccp.json
            surfquake rf_ccp -c config_rf_ccp.json --plot_only
        """)
    if cfg is None:
        return
    CCPRunner(cfg).run(plot_only=parsed_args.plot_only)



def _rf_map():
    """
    Command-line interface for the global map of teleseismic events and stations.
    """
    from surfquakecore.receiver_functions.rf_map import DEFAULT_MAP_CONFIG, plot_event_map

    cfg, _ = _rf_json_command(
        prog="rf_map",
        description="Global map (azimuthal equidistant) of teleseismic events and stations",
        default_config=DEFAULT_MAP_CONFIG,
        required_keys=("inventory_file", "catalog_file", "output_file"),
        epilog="""
        Overview:

            Azimuthal equidistant map centred on the centroid of the stations: the distance from the
            network is the radius and the back-azimuth the direction, so the coverage of the receiver
            functions is read directly. It shows:
                - the stations and the events of the catalog
                - the distance range used (shaded) and distance circles
                - continents and sea in different colours (Cartopy, Natural Earth)
                - hypocentres sized by magnitude; events used coloured by depth or magnitude, the others in grey
                - a rose diagram of the back-azimuth coverage of the events used

            "Events used" are those inside min/max_distance and above min_magnitude or, if rf_file is
            given, the events with at least one accepted receiver function in rfs.h5.

            The first run downloads the Natural Earth coastlines (Cartopy); if Cartopy or the data are not
            available, the azimuthal equidistant map is drawn as a polar plot without continents.

        JSON config keys:
            inventory_file    [REQUIRED] StationXML
            catalog_file      [REQUIRED] QuakeML catalog (e.g. the one used by rf_cut)
            output_file       [REQUIRED] Figure (png, pdf, svg ...)
            rf_file           [OPTIONAL] rfs.h5 of rf_compute: mark the events with accepted RFs
            networks/stations [OPTIONAL] Inventory filters, wildcards allowed (default: "*")
            min/max_distance  [OPTIONAL] Distance range in deg (default: 30-90)
            min_magnitude     [OPTIONAL] Minimum magnitude (default: 5.5)
            color_by          [OPTIONAL] depth or magnitude (default: depth); symbol size is always magnitude
            projection        [OPTIONAL] azimuthal_equidistant (default), orthographic (globe, < 90 deg),
                                         robinson, mollweide or platecarree; centred on the network
            land_color        [OPTIONAL] Colour of the continents (default: #e8dcc4)
            ocean_color       [OPTIONAL] Colour of the sea (default: #cfe3f3)
            resolution        [OPTIONAL] Natural Earth resolution: 110m, 50m or 10m (default: 110m)
            distance_circles  [OPTIONAL] Circles in deg (default: [30, 60, 90, 120, 150])
            baz_rose          [OPTIONAL] Back-azimuth rose diagram (default: true)
            baz_bin           [OPTIONAL] Rose bin width in deg (default: 10)
            title             [OPTIONAL] Figure title (default: automatic)
            show              [OPTIONAL] Open the figure interactively (default: false)

        Usage Examples:

            surfquake rf_map --generate config_rf_map.json
            surfquake rf_map -c config_rf_map.json
        """)
    if cfg is None:
        return
    plot_event_map(cfg)

# ------------------------------------------------------------------
# Section 8: synthetic seismograms (optional package fk-synthetics)
#   surfquake hspec96    -> hspec96.grn (Green's functions, frequency domain)
#   surfquake hpulse96   -> Green's functions in time (H5 files)
#   surfquake synthetics -> seismograms for a DC / MT / explosion / force
# The options live in fk_synthetics.cli.main; these wrappers only check
# that the optional package is installed and set the program name.
# ------------------------------------------------------------------

def _fk_command(func_name: str, command: str, needs_kernel: bool = False):
    from surfquakecore.utils.optional_synth import require_synth
    try:
        require_synth(kernel=needs_kernel)
    except ImportError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    import importlib
    fk_cli = importlib.import_module("fk_synthetics.cli.main")
    getattr(fk_cli, func_name)(prog=f"{__entry_point_name} {command}")


def _hspec96():
    """surfquake hspec96: prepare (hprep96) and run the hspec96 Fortran kernel."""
    _fk_command("_hspec96py", "hspec96", needs_kernel=True)


def _hpulse96():
    """surfquake hpulse96: Green's functions from hspec96.grn to the time domain."""
    _fk_command("_hpulse96py", "hpulse96")


def _synthetics():
    """surfquake synthetics: combine Green's functions into seismograms."""
    _fk_command("_synthetics", "synthetics")


# ------------------------------------------------------------------
# Section 9: surface-wave dispersion (surf96, Numba accelerated)
# ------------------------------------------------------------------

def _surfdisp():
    """surfquake surfdisp: dispersion curves of a CPS model96 file."""
    arg_parse = ArgumentParser(
        prog=f"{__entry_point_name} surfdisp",
        description="Rayleigh and Love phase / group velocity dispersion curves of a "
                    "1-D model (CPS model96 format), computed with surf96.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog=f"""
Output is a CSV file with columns
    period, phase_velocity_rayleigh, phase_velocity_love,
            group_velocity_rayleigh, group_velocity_love
(higher modes add ..._mode1, ..._mode2; 'nan' where a mode does not exist).
Flat or spherical earth is taken from the model header (override with --flat / --sph).

Examples:
  {__entry_point_name} surfdisp -M DOCTAR-1D.out
  {__entry_point_name} surfdisp -M model.d -o disp.csv --pmin 1 --pmax 150 --np 100
  {__entry_point_name} surfdisp -M model.d -w rayleigh -n 3 --plot
  {__entry_point_name} surfdisp -M model.d -p 1,2,5,10,20,50
  {__entry_point_name} surfdisp -M model.d -p periods.txt --phase-only
""")
    arg_parse.add_argument("-M", "--model", required=True, help="Model file (CPS model96)")
    arg_parse.add_argument("-o", "--out", default=None,
                           help="Output CSV (default: <model name>_dispersion.csv next to the model)")
    arg_parse.add_argument("-w", "--wave", choices=["rayleigh", "love", "both"], default="both",
                           help="Wave type (default: both)")
    arg_parse.add_argument("-n", "--nmodes", type=int, default=1,
                           help="Number of modes, 1 = fundamental only (default: 1)")
    arg_parse.add_argument("-p", "--periods", default=None,
                           help="Periods (s): comma list '1,2,5' or a file with periods in the "
                                "first column. Overrides --pmin/--pmax/--np")
    arg_parse.add_argument("--pmin", type=float, default=1.0, help="Minimum period, s (default: 1)")
    arg_parse.add_argument("--pmax", type=float, default=150.0, help="Maximum period, s (default: 150)")
    arg_parse.add_argument("--np", dest="npts", type=int, default=100,
                           help="Number of periods (default: 100)")
    arg_parse.add_argument("--lin", action="store_true",
                           help="Linearly spaced periods (default: logarithmic)")
    arg_parse.add_argument("--phase-only", action="store_true",
                           help="Phase velocity only (no group velocity, faster)")
    earth = arg_parse.add_mutually_exclusive_group()
    earth.add_argument("--flat", action="store_true", help="Treat the model as flat earth")
    earth.add_argument("--sph", action="store_true",
                       help="Treat the model as spherical earth (earth-flattening)")
    arg_parse.add_argument("--plot", action="store_true",
                           help="Also save a figure (same name as the CSV, .png)")
    parsed = arg_parse.parse_args()

    from pathlib import Path
    import numpy as np
    from surfquakecore.surf_disp.disp_tools import (
        read_model96, make_periods, dispersion_table, write_dispersion_csv, plot_dispersion)

    try:
        model, iflsph, title = read_model96(parsed.model)
        if parsed.flat:
            iflsph = 0
        elif parsed.sph:
            iflsph = 1
        periods = make_periods(parsed.pmin, parsed.pmax, parsed.npts,
                               "lin" if parsed.lin else "log", parsed.periods)
        if parsed.nmodes < 1:
            raise ValueError("--nmodes must be >= 1")
    except (OSError, ValueError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    waves = ("rayleigh", "love") if parsed.wave == "both" else (parsed.wave,)
    model_path = Path(parsed.model)
    out = Path(parsed.out) if parsed.out else model_path.with_name(model_path.stem + "_dispersion.csv")

    print(f"Model : {model_path}  ({title}; {model.nlayer} layers incl. halfspace, "
          f"{'spherical' if iflsph else 'flat'} earth"
          f"{', water layer on top' if model.vs[0] <= 0 else ''})")
    print(f"Periods: {periods.size} from {periods[0]:g} to {periods[-1]:g} s; "
          f"waves: {', '.join(waves)}; modes: {parsed.nmodes}; "
          f"{'phase' if parsed.phase_only else 'phase + group'} velocity")

    table = dispersion_table(model, periods, waves=waves, nmodes=parsed.nmodes,
                             group=not parsed.phase_only, iflsph=iflsph)
    write_dispersion_csv(table, out)
    print(f"Written: {out}")
    for c in table:
        if c != "period":
            nfound = int(np.isfinite(table[c]).sum())
            if nfound < periods.size:
                print(f"  note: {c} found at {nfound} of {periods.size} periods (nan elsewhere)")
    if parsed.plot:
        png = plot_dispersion(table, out.with_suffix(".png"), title=f"{model_path.name}: {title}")
        print(f"Figure : {png}")


if __name__ == "__main__":
    freeze_support()
    main()

