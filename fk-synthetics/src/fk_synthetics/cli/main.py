# --------------------------------------------------------------------
# -*- coding: utf-8 -*-

""""
Author: Roberto Cabieces Diaz
Command Line Interface: python -m fk_synthetics.cli.main
"""
# --------------------------------------------------------------------

import argparse
import glob
import sys
import time
import warnings
import os
import shutil
from dataclasses import dataclass
from multiprocessing import freeze_support
from typing import Optional
from obspy import Stream
from fk_synthetics.hprep96 import hprep96
from fk_synthetics.hpulse96 import HPulse96, read_hspec96_grn
from fk_synthetics.runner import HSpec96
from fk_synthetics.synthetic import GreensToSeismogram

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
__entry_point_name = "fk"


def _set_prog(p: argparse.ArgumentParser, default: str, prog: str) -> None:
    """Help-text examples are written for the stand-alone `fk` command;
    rewrite them to the program name actually used (e.g. "surfquake hpulse96")."""
    p.epilog = (p.epilog or "").replace(default, prog)

@dataclass
class _CliActions:
    name: str
    run: callable
    description: str = ""

def _create_actions():
    _actions = {

        "hspec96py": _CliActions(
            name="hspec96py", run=_hspec96py, description=f"Type {__entry_point_name} -h for help.\n"),

        "hpulse96py": _CliActions(
            name="hpulse96py", run=_hpulse96py, description=f"Type {__entry_point_name} -h for help.\n"),

        "synthetics": _CliActions(
            name="synthetics", run=_synthetics, description=f"Type {__entry_point_name} -h for help.\n")
    }

    return _actions

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=__entry_point_name,
        description="Frequency–Wavenumber synthetic seismogram tools",
    )

    sub = p.add_subparsers(
        title="Available subcommands",
        dest="command",
        metavar="COMMAND",
    )

    # ---- hprep96py ----
    sp = sub.add_parser(
        "hspec96py",
        help="Prepare FK integration input (writes hspec96.dat)",
        description="Preparation Frequency-Wavenumber Integration (writes hspec96.dat).",
    )
    sp.set_defaults(func=lambda _args: _hspec96py())

    # ---- hpulse96py ----
    sp = sub.add_parser(
        "hpulse96py",
        help="Convolve Green's functions with a source time function",
        description="Python port of Herrmann HPULSE96 (CPS VI). Reads hspec96.grn and performs convolution.",
    )
    sp.set_defaults(func=lambda _args: _hpulse96py())

    # ---- synthetics ----
    sp = sub.add_parser(
        "synthetics",
        help="Synthesize seismograms from hpulse96 Green's functions",
        description="Reads hpulse96 Green's functions and synthesizes seismograms (DC/MT/Explosion/Point-force).",
    )
    sp.set_defaults(func=lambda _args: _synthetics())

    return p

def main(argv: Optional[str] = None):
    # actions must be always the first arguments after the command fk
    try:
        input_action = sys.argv.pop(1)
    except IndexError:
        input_action = ""

    actions = _create_actions()

    if action := actions.get(input_action, None):
        action.run()
    else:
        print(f"- Possible fk commands are: {', '.join(actions.keys())}\n"
              f"- Command documentation typing: fk command -h ")


def _hspec96py(prog: str = "fk hspec96py") -> None:
    """Command `fk hspec96py`; `prog` lets a host CLI (e.g. surfquake) reuse it."""

    p = argparse.ArgumentParser(
        prog=prog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog = """

        Overview:
        The main porpuse of this program is to generate Green's Functions in frequency domain. 
        Given an earth model and a set of range distance, source and receiver depths, 
        it computes Greens functions storaging the Green's functions at file hspec96.grn 
        This permits creating record sections for vertical seismic profiling as well as ordinary refraction lines.

        Notes:
        To generate synthetics as free as possible from numerical artifacts, due to the time and 
        space domain periodicity caused by sampling in the frequency - wav enumber domain, 
        certain parameters must be carefully defined. These are α and L. α is used to alleviate 
        the time domain periodicity, and should be such that α N∆t ≈ 2. 5, which usually works well 
        unless the layer multiples do not decay rapidly. This default choice ensures that arrivals 
        that wrap around to interfere with the desired signal are reduced by a factor of e 2.5. 
        The wavenumber sampling is ∆k = 2 π / L, where the L parameter is defined using the criteria 
        developed by Bouchon. Unless overridden by specific command line arguments, 
        the program will attempt to define suitable values of α and L.
        
        
        Example usage:
        
        fk hspec96py -d "./command_test/distances.txt" -M "./command_test/earth_model_slim.txt" --out "./command_test"
        
        """
    )

    p.add_argument("-M",    dest="mname",  required=True, metavar="model",
                   help="Path to the Earth model file")

    p.add_argument("-d",    dest="dfile",  required=True, metavar="dfile",
                   help="Distance file (DIST DT NPTS T0 VRED per line)")

    p.add_argument("-HS",   dest="hs",     type=float, default=0.0,
                   metavar="hs",   help="Source depth km (default 0)")

    p.add_argument("-HR",   dest="hr",     type=float, default=0.0,
                   metavar="hr",   help="Receiver depth km (default 0)")

    p.add_argument("-FHS",  dest="hsfile", default="",  metavar="srcdep",
                   help="Source depth file (overrides -HS)")

    p.add_argument("-FHR",  dest="hrfile", default="",  metavar="recdep",
                   help="Receiver depth file (overrides -HR)")

    # Boundary conditions: top
    top = p.add_mutually_exclusive_group()
    top.add_argument("-TF", dest="jtop", action="store_const", const=1,
                     help="Top free surface (default)")

    top.add_argument("-TR", dest="jtop", action="store_const", const=2,
                     help="Top rigid surface")

    top.add_argument("-TH", dest="jtop", action="store_const", const=0,
                     help="Top is halfspace")

    # Boundary conditions: bottom
    bot = p.add_mutually_exclusive_group()

    bot.add_argument("-BH", dest="jbot", action="store_const", const=0,
                     help="Bottom halfspace (default)")

    bot.add_argument("-BF", dest="jbot", action="store_const", const=1,
                     help="Bottom free surface")

    bot.add_argument("-BR", dest="jbot", action="store_const", const=2,
                     help="Bottom rigid surface")

    # Green's function set
    gf = p.add_mutually_exclusive_group()

    gf.add_argument("-ALL",  dest="ieqex", action="store_const", const=2,
                    help="All GFs (default)")

    gf.add_argument("-EQ",   dest="ieqex", action="store_const", const=4,
                    help="Earthquake GFs only")

    gf.add_argument("-EX",   dest="ieqex", action="store_const", const=3,
                    help="Explosion GFs only")

    gf.add_argument("-SH",   dest="ieqex", action="store_const", const=6,
                    help="SH only")

    p.add_argument("-CMIN",  dest="cmin",   type=float, help = "Min Phase velocity filter band", default=-1.0)

    p.add_argument("-C1",    dest="c1",     type=float, default=-1.0, help = "Phase velocity filter band")

    p.add_argument("-C2",    dest="c2",     type=float, default=-1.0,  help = "Phase velocity filter band")

    p.add_argument("-CMAX",  dest="cmax",   type=float, help = "Max Phase velocity filter band", default=-1.0)

    p.add_argument("-XL",    dest="xleng",  type=float, default=-1.0,
                   metavar="xleng", help="Wavenumber integration length [km], (default automatic determination) ∆k = 6. 2831853/xleng")

    p.add_argument("-XF",    dest="xfac",   type=float, default=4.0,
                   help = "Upper bound in wave num integration parameter at a given frequency is k = xfac 2 π f / vmin")

    p.add_argument("-ML",    dest="flmult", type=float, default=1.0,
                   metavar="mul",  help="xleng multiplier (>= 1),  (default 1.0)")

    p.add_argument("-NDEC",  dest="ndec",   type=int,   default=1,
                   help = "decimate the time series (default 1)")

    p.add_argument("-ALP",   dest="alphat", type=float, default=2.5,
                   help = "time-domain damping factor  (default 2.5). The end of the trace is reduced "
                          "by a factor of exp(−alp) to reduce the effects of the DFT periodicity "
                          "and to remove poles from the real wavenumber axis")

    # Time-offset convention
    t0mode = p.add_mutually_exclusive_group()

    t0mode.add_argument("-Z", dest="dstcor", action="store_const", const=1,
                        help="t0 = tshift + abs(source depth - receiver depth)/vred")

    t0mode.add_argument("-R", dest="dstcor", action="store_const", const=2,
                        help="t0 = tshift + sqrt(r^2+z^2) / vred")

    p.add_argument("-V",    dest="verbose", action="store_true",
                   help="Verbose output")

    p.add_argument("--out", dest="out", default=".",
                   help="Output folder; hspec96.dat and hspec96.grn are written there "
                        "(default: current folder). A path ending in .dat is also "
                        "accepted and means its folder.")

    _set_prog(p, "fk hspec96py", prog)
    args = p.parse_args()

    # Assemble jbdry from independent jtop / jbot flags
    jtop = args.jtop if args.jtop is not None else 1   # default: free surface
    jbot = args.jbot if args.jbot is not None else 0   # default: halfspace
    jbdry = 10 * jtop + jbot

    dstcor = args.dstcor if args.dstcor is not None else 0
    ieqex  = args.ieqex  if args.ieqex  is not None else 2
    flmult = max(1.0, args.flmult)

    # hspec96 (Fortran) runs inside the output folder and re-opens the model
    # by the name stored in hspec96.dat (character*80).  Give it a short
    # local copy, so relative or long paths cannot break it.
    # --out is the output folder (like hpulse96/synthetics). A path ending in
    # .dat (old usage) means its folder.  hspec96 (Fortran) always reads a
    # control file called hspec96.dat in its working folder.
    out = make_abs(args.out)
    if out.lower().endswith(".dat"):
        if os.path.basename(out) != "hspec96.dat":
            print(f"[WARNING] hspec96 needs its control file to be called hspec96.dat; "
                  f"writing {os.path.join(os.path.dirname(out), 'hspec96.dat')}")
        workdir = os.path.dirname(out)
    else:
        workdir = out
    os.makedirs(workdir, exist_ok=True)
    local_model = os.path.join(workdir, "model96.d")
    if os.path.abspath(args.mname) != local_model:
        shutil.copyfile(args.mname, local_model)
    cwd = os.getcwd()
    dfile, hsfile, hrfile = make_abs(args.dfile), make_abs(args.hsfile), make_abs(args.hrfile)
    os.chdir(workdir)
    try:
        _run_hprep96_cli(args, dfile, hsfile, hrfile, jbdry, ieqex, dstcor, flmult)
    finally:
        os.chdir(cwd)

    hs = HSpec96(workdir=workdir, keep_workdir=True)
    try:
        grn = hs.run_hspec()
    except RuntimeError as e:          # HSpec96Error is a RuntimeError
        print(f"[ERROR] {e}")
        sys.exit(1)
    print(f"Green's functions written to {grn}")


def _run_hprep96_cli(args, dfile, hsfile, hrfile, jbdry, ieqex, dstcor, flmult) -> None:
    hprep96(
        mname    = "model96.d",
        dfile    = dfile,
        hs       = args.hs,
        hr       = args.hr,
        hsfile   = hsfile,
        hrfile   = hrfile,
        jbdry    = jbdry,
        ieqex    = ieqex,
        cmin     = args.cmin,
        c1       = args.c1,
        c2       = args.c2,
        cmax     = args.cmax,
        xleng    = args.xleng,
        xfac     = args.xfac,
        ndec     = args.ndec,
        dstcor   = dstcor,
        alphat   = args.alphat,
        flmult   = flmult,
        out_file = "hspec96.dat",
        verbose  = args.verbose)

def _hpulse96py(prog: str = "fk hpulse96py") -> None:
    """Command `fk hpulse96py`; `prog` lets a host CLI (e.g. surfquake) reuse it."""

    p = argparse.ArgumentParser(
        prog=prog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog = """

        Overview:
        hpulse96 takes frequency-domain Green’s functions computed by hspec96 and converts them into 
        time-domain Green’s functions convolved with a source-time function.
        
        Notes: 
        If the model is km, km/s, gm/cmˆ3 then the Green's Function units are:
        
            - Acceleration (-A) cm/s/s for a moment of 1.0e+20 dyne-cm or a force of 1.0e+15 dyne
            - Velocity (-V) cm/s for a moment of 1.0e+20 dyne-cm or a force of 1.0e+15 dyne
            - Displacement (-D) for a moment of 1.0e+20 dyne-cm or a force of 1.0e+15 dyne
            - Pressure In a fluid the stress is in Pa for a moment of 1.0e+16 dyne-cm or force 1.0e+14 dyne

        Example usage:
        fk hpulse96py -p -l 1 -V --grn "./command_test/hspec96.grn" --out "./command_test/green"
        """
    )

    shape = p.add_mutually_exclusive_group(required=True)

    shape.add_argument("-t", dest="pulse_type", action="store_const",
                       const="triangular", help="Triangular pulse of base 2 L dt")

    shape.add_argument("-p", dest="pulse_type", action="store_const",
                       const="parabolic",  help="Parabolic Pulse of base 4 L dt")

    shape.add_argument("-o", dest="pulse_type", action="store_const",
                       const="ohnaka",     help="Ohnaka pulse with parameter alpha")

    shape.add_argument("-i", dest="pulse_type", action="store_const",
                       const="dirac",      help="Dirac Delta function")

    shape.add_argument("-F", dest="rfile", metavar="RFILE",
                       help="User-supplied pulse file (ASCII): first line 'npts dt', "
                            "then the npts samples (free format). A pulse with a "
                            "different dt is resampled to the Green's function dt")

    p.add_argument("-l",  dest="ntau",  type=int,   default=1,  metavar="L",
                   help="Duration control parameter (default 1)" )

    p.add_argument("-a",  dest="alpha", type=float, default=1.0, metavar="ALPHA",
                   help="Shape parameter for Ohnaka pulse" )

    dva = p.add_mutually_exclusive_group()

    dva.add_argument("-D", dest="idva", action="store_const", const=0,
                     help="Output is ground displacment")

    dva.add_argument("-V", dest="idva", action="store_const", const=1,
                     help="Output is ground velocity (default)")

    dva.add_argument("-A", dest="idva", action="store_const", const=2,
                     help="Output is ground acceleration")

    p.add_argument("-m", dest="xmult",   type=float, default=1.0)

    p.add_argument("-Z", dest="dozero",  action="store_true",
                   help="zero phase triangular/parabolic pulse")

    p.add_argument("-STEP", dest="dostep",  action="store_true",  default=True,
                   help = "steplike integral of aboce pulses")

    p.add_argument("-IMP", dest="dostep",  action="store_false",
                   help = "impulse like pulse with unit area steplike (forces impulse like)")

    p.add_argument("--grn", default="hspec96.grn",  help="Input to Green's Funtions (*.grn file)")

    p.add_argument("--out", help="Output folder to write the H5 (modified mseed files)")

    p.add_argument("--net", default="SY",    help="network code")

    p.add_argument("--sta", default="GRN", help="station code")

    p.add_argument("--exact-fft", dest="fast", action="store_false",
                   help="Use exact Fortran butterfly FFT (slower)")

    _set_prog(p, "fk hpulse96py", prog)
    args = p.parse_args()
    if args.rfile is not None:
        args.pulse_type = "user"
    if args.idva is None:
        args.idva = 1

    grn = read_hspec96_grn(make_abs(args.grn)) # Green Functions in memory

    st  = HPulse96(
        pulse_type   = args.pulse_type,
        ntau         = args.ntau,
        alpha        = args.alpha,
        idva         = args.idva,
        xmult        = args.xmult,
        rfile        = args.rfile,
        dozero       = args.dozero,
        dostep       = args.dostep,
        use_fast_fft = args.fast,
        network      = args.net,
        station      = args.sta,
        outputdir    = make_abs(args.out)).run(grn)

    print(f"Wrote {len(st)} traces → {args.out}")
    for tr in st:
        print(f"  {tr.id}  npts={tr.stats.npts}  "
              f"dt={tr.stats.delta:.4f}s  start={tr.stats.starttime}")


def _synthetics(prog: str = "fk synthetics") -> None:
    """Command `fk synthetics`; `prog` lets a host CLI (e.g. surfquake) reuse it."""


    p = argparse.ArgumentParser(
        prog=prog,
        epilog="""

            Overview:
            Synthetics converts Green’s functions into a three component time history for a 
            particular source mechanism - double couple, general moment tensor or point force.

            Notes: 
            Output is storaged as H5 mseed trace files. The file names already have information of source depth, 
            receiver depth and distance. The files also have a header with this information. 
            It is strongly recommended that users explore the output using 
            surfquake (https://projectisp.github.io/surfquaketutorial.github.io/)
            
            Example usage:
            fk synthetics --grn "./command_test/green/*" -DC -D 45 -S 45 -R 45 -B 180 -MW 3.5 --out "./command_test/synth"
            """
    )

    # Source type (mutually exclusive)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("-DC", dest="source_type", action="store_const", const="dc",
                     help="Double couple (requires -D -S -R)")
    src.add_argument("-E", dest="source_type", action="store_const", const="explosion",
                     help="Explosion")
    src.add_argument("-MT", dest="source_type", action="store_const", const="mt",
                     help="Moment tensor (requires -XX -YY -ZZ -XY -XZ -YZ)")
    src.add_argument("-PF", dest="source_type", action="store_const", const="pf",
                     help="Point force (requires -FX -FY -FZ)")

    # Double couple parameters
    p.add_argument("-D", dest="dip", type=float, metavar="DIP",
                   help="Dip angle (degrees)")
    p.add_argument("-S", dest="strike", type=float, metavar="STRIKE",
                   help="Strike angle (degrees)")
    p.add_argument("-R", dest="rake", type=float, metavar="RAKE",
                   help="Rake angle (degrees)")

    # Moment tensor elements
    p.add_argument("-XX", dest="Mxx", type=float, metavar="MXX", help="Mxx (dyne-cm)")
    p.add_argument("-YY", dest="Myy", type=float, metavar="MYY", help="Myy (dyne-cm)")
    p.add_argument("-ZZ", dest="Mzz", type=float, metavar="MZZ", help="Mzz (dyne-cm)")
    p.add_argument("-XY", dest="Mxy", type=float, metavar="MXY", help="Mxy (dyne-cm)")
    p.add_argument("-XZ", dest="Mxz", type=float, metavar="MXZ", help="Mxz (dyne-cm)")
    p.add_argument("-YZ", dest="Myz", type=float, metavar="MYZ", help="Myz (dyne-cm)")

    # Point force components
    p.add_argument("-FX", dest="fx", type=float, metavar="FX", help="Force North (dynes)")
    p.add_argument("-FY", dest="fy", type=float, metavar="FY", help="Force East (dynes)")
    p.add_argument("-FZ", dest="fz", type=float, metavar="FZ", help="Force Down (dynes)")

    # Scalar moment
    mom = p.add_mutually_exclusive_group()
    mom.add_argument("-M0", dest="M0", type=float, metavar="M0",
                     help="Scalar moment (dyne-cm, default 1e20)")
    mom.add_argument("-MW", dest="Mw", type=float, metavar="MW",
                     help="Moment magnitude")

    # Azimuths
    p.add_argument("-A", dest="azimuth", type=float, default=0.0, metavar="AZ",
                   help="Source→station azimuth (degrees, default 0)")
    p.add_argument("-B", dest="back_azimuth", type=float, metavar="BAZ",
                   help="Station→source azimuth (degrees, required for ZNE)")

    # Output orientation
    p.add_argument("-ROT", dest="rotation", action="store_true",
                   help="Output Z, R, T components (default: Z, N, E)")

    # I/O
    p.add_argument("--grn", required=True, metavar="PATTERN",
                   help="Input Green's function folder (Please use wildcards e.g., ./*)")

    p.add_argument("--out", default="synthetic_output", metavar="DIR",
                   help="Output directory (default: synthetic_output)")

    _set_prog(p, "fk synthetics", prog)
    args = p.parse_args()

    # Validate source-specific parameters
    if args.source_type == "dc":
        if args.dip is None or args.strike is None or args.rake is None:
            p.error("Double couple (-DC) requires -D, -S, and -R")
    elif args.source_type == "mt":
        if any(v is None for v in (args.Mxx, args.Myy, args.Mzz, args.Mxy, args.Mxz, args.Myz)):
            p.error("Moment tensor (-MT) requires -XX, -YY, -ZZ, -XY, -XZ, -YZ")
    elif args.source_type == "pf":
        if args.fx is None or args.fy is None or args.fz is None:
            p.error("Point force (-PF) requires -FX, -FY, -FZ")

    # Set output orientation
    output = "ZRT" if args.rotation else "ZNE"

    # Validate BAZ for ZNE
    if output == "ZNE" and args.back_azimuth is None:
        p.error("ZNE output requires -B (back azimuth). Use -ROT for ZRT output.")

    # Read Green's functions
    from obspy import read
    grn_files = sorted(glob.glob(make_abs(args.grn)))
    if not grn_files:
        p.error(f"No files matched pattern: {args.grn}")

    print(f"Reading {len(grn_files)} Green's function files...")
    st_gf = Stream()
    for f in grn_files:
        st_gf += read(f)
    print(f"  Loaded {len(st_gf)} traces")

    # Build source parameters
    kwargs = {
        "output": output,
        "azimuth_deg": args.azimuth,
        "back_azimuth_deg": args.back_azimuth,
        "write_h5_outdir": make_abs(args.out),
        "return_type": "list"}

    if args.source_type == "dc":
        kwargs.update({"strike_deg": args.strike, "dip_deg": args.dip, "rake_deg": args.rake})
    elif args.source_type == "explosion":
        kwargs["explosion"] = True
    elif args.source_type == "mt":
        kwargs.update({
            "Mxx": args.Mxx, "Myy": args.Myy, "Mzz": args.Mzz,
            "Mxy": args.Mxy, "Mxz": args.Mxz, "Myz": args.Myz
        })
    elif args.source_type == "pf":
        kwargs.update({"fx": args.fx, "fy": args.fy, "fz": args.fz})

    if args.M0 is not None:
        kwargs["M0"] = float(args.M0)
    if args.Mw is not None:
        kwargs["Mw"] = float(args.Mw)

    # Synthesize
    print("Synthesizing seismograms...")
    syn_list = GreensToSeismogram().synthesize(st_gf, **kwargs)

    # Print summary
    total_traces = sum(len(st) for st in syn_list)
    print(f"Wrote {total_traces} synthetic traces → {args.out}/")
    for st in syn_list[:3]:
        for tr in st:
            hp = tr.stats.get("hpulse96", {}) or {}
            dist = hp.get("distkm", "?")
            hs = hp.get("evdep", "?")
            hr = hp.get("stelev", "?")
            print(f"  {tr.id}  r={dist}km hs={hs}km hr={hr}km  "
                  f"npts={tr.stats.npts}  dt={tr.stats.delta:.4f}s")

    if len(syn_list) > 3:
        print(f"  ... ({len(syn_list) - 3} more blocks)")


def make_abs(path: Optional[str]) -> Optional[str]:
    return os.path.abspath(path) if path else None


if __name__ == "__main__":
    freeze_support()
    main()