from __future__ import annotations
import contextlib
import importlib
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union, List
from .hprep96 import hprep96
DepthRange = Union["SourceDepths", "ReceiverDepths"]
DepthInput = Union[Sequence[float], Sequence[DepthRange]]

def _load_fortran():
    module = importlib.import_module("fk_synthetics._hspec96")
    return module


def has_hspec96() -> bool:
    """True when the f2py extension fk_synthetics._hspec96 was built."""
    try:
        _load_fortran()
        return True
    except ImportError:
        return False


class HSpec96Error(RuntimeError):
    """hspec96 failed. ``log`` holds its console output (isolated runs)."""

    def __init__(self, msg: str, log: str = ""):
        super().__init__(msg if not log else f"{msg}\n--- hspec96 output ---\n{log[-4000:]}")
        self.log = log


# hspec96 reads the model name from hspec96.dat into character*80
_FORTRAN_NAME_LEN = 80
# files a previous (possibly interrupted) hspec96 run may leave behind;
# a left-over hspec96.bin makes hspec96 *resume* that run
_HSPEC96_SCRATCH = ("hspec96.bin", "hspec96.tmp", "hspec96.grn")


def _expand_depths(specs: Sequence[DepthRange]) -> List[float]:
    out: List[float] = []
    for s in specs:
        h_ini = float(s.h_ini)
        h_end = float(s.h_end)
        h_res = float(s.h_res)
        if h_res <= 0:
            raise ValueError(f"h_res must be > 0, got {h_res}")
        if h_end < h_ini:
            raise ValueError(f"h_end must be >= h_ini, got {h_ini}..{h_end}")

        # inclusive range with floating tolerance
        n = int(math.floor((h_end - h_ini) / h_res + 1e-9)) + 1
        for k in range(n):
            out.append(h_ini + k * h_res)

        # if we missed end due to float, force include it
        if abs(out[-1] - h_end) > 1e-6:
            out.append(h_end)
    return out

def make_distances(r_ini, r_end, r_step, dt=0.05, npts=2048, t0=0.0, vred=0.0):
    r = r_ini
    out = []
    while r <= r_end + 1e-9:
        out.append(DistanceSpec(r, dt, npts, t0, vred))
        r += r_step
    return out

@contextlib.contextmanager
def _pushd(path: Union[str, Path]):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)

@contextlib.contextmanager
def _cps_argv(args: Sequence[str]):
    prev = os.environ.get("CPS_ARGV")
    os.environ["CPS_ARGV"] = " ".join(args)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("CPS_ARGV", None)
        else:
            os.environ["CPS_ARGV"] = prev


@dataclass(frozen=True)
class DistanceSpec:
    dist_km: float
    dt_s: float
    npts: int
    t0_s: float = 0.0
    vred_km_s: float = 0.0

@dataclass(frozen=True)
class SourceDepths:
    h_ini: float
    h_end: float
    h_res: float

@dataclass(frozen=True)
class ReceiverDepths:
    h_ini: float
    h_end: float
    h_res: float

def _map_top(top: str) -> int:
    top = top.upper()
    mapping = {"TF": 1, "TR": 2, "TH": 0}
    if top not in mapping:
        raise ValueError(f"Invalid top={top!r}. Use one of {sorted(mapping)}")
    return mapping[top]


def _map_bottom(bottom: str) -> int:
    bottom = bottom.upper()
    mapping = {"BH": 0, "BF": 1, "BR": 2}
    if bottom not in mapping:
        raise ValueError(f"Invalid bottom={bottom!r}. Use one of {sorted(mapping)}")
    return mapping[bottom]


def _map_greens(greens: str) -> int:
    greens = greens.upper()
    mapping = {"ALL": 2, "EQ": 4, "EX": 3, "SH": 6}
    if greens not in mapping:
        raise ValueError(f"Invalid greens={greens!r}. Use one of {sorted(mapping)}")
    return mapping[greens]


class HSpec96:
    """
    Prepares hspec96.dat via the Python hprep96 library call.

    This class only handles the "prep" stage (writing hspec96.dat).
    You can then run your Fortran hspec96 engine using that control file.
    """

    def __init__(self, workdir: Union[str, Path] = "./run", keep_workdir: bool = True):
        self.workdir = Path(workdir)
        self.keep_workdir = keep_workdir

    def prepare(
        self, model_file: Union[str, Path], distances: Sequence[DistanceSpec], src_depth_km: float = 0.0,
            rec_depth_km: float = 0.0, alp: float = 2.5, top: str = "TF", bottom: str = "BH", greens: str = "ALL",
        xl: Optional[float] = None, xf: Optional[float] = None, ml: Optional[float] = None, ndec: int = 1,
        Z: bool = False, R: bool = False, verbose: bool = False, out_name: str = "hspec96.dat",
        src_depth: Sequence[SourceDepths] = None,
        rec_depth: Sequence[ReceiverDepths] = None) -> Path:

        src_depth_file = None
        receiver_depth_file = None

        self.workdir.mkdir(parents=True, exist_ok=True)

        model_file = Path(model_file).resolve()
        if not model_file.is_file():
            raise FileNotFoundError(f"Model file not found: {model_file}")
        # hspec96 (Fortran) re-opens the model by the name written in
        # hspec96.dat, read into character*80: a longer absolute path is
        # truncated and hspec96 STOPs.  Use a short local copy instead.
        local_model = (self.workdir / "model96.d").resolve()
        if model_file != local_model:
            shutil.copyfile(model_file, local_model)
        dfile = (self.workdir / "distances.txt").resolve()
        self._write_distance_file(distances, dfile)

        if src_depth:
            src_depth_file = (self.workdir / "source_depth.txt").resolve()
            self._write_depth_file(src_depth, src_depth_file)

        if rec_depth:
            receiver_depth_file = (self.workdir / "receiver_depth.txt").resolve()
            self._write_depth_file(rec_depth, receiver_depth_file)

        # Map CLI-style options to hprep96 numeric flags
        jtop = _map_top(top)
        jbot = _map_bottom(bottom)
        jbdry = 10 * jtop + jbot

        ieqex = _map_greens(greens)

        # dstcor: 0 none, 1 (-Z), 2 (-R)
        if Z and R:
            raise ValueError("Choose only one of Z or R (they are mutually exclusive).")
        dstcor = 1 if Z else (2 if R else 0)

        # hprep96 expects -1.0 meaning "auto" for xleng/cmin/c1/c2/cmax
        xleng = float(xl) if xl is not None else -1.0
        xfac = float(xf) if xf is not None else 4.0

        flmult = float(ml) if ml is not None else 1.0
        flmult = max(1.0, flmult)

        out_path = (self.workdir / out_name).resolve()

        # Run inside workdir so relative paths / outputs behave like the CLI program
        with _pushd(self.workdir):
            hprep96(mname=local_model.name, dfile=str(dfile), hs=float(src_depth_km),
                hr=float(rec_depth_km), hsfile=str(src_depth_file) if src_depth_file else None,
                hrfile=str(receiver_depth_file) if receiver_depth_file else None, jbdry=int(jbdry), ieqex=int(ieqex),
                # keep defaults for these unless you want to expose them:
                cmin=-1.0, c1=-1.0, c2=-1.0, cmax=-1.0, xleng=xleng, xfac=xfac, ndec=int(ndec), dstcor=int(dstcor),
                alphat=float(alp), flmult=float(flmult), out_file=str(out_path.name), verbose=bool(verbose))

        if not out_path.exists():
            raise RuntimeError(f"Expected {out_path} to be created by hprep96")

        return out_path

    def run_hspec(self, hankel: bool = False, A: Optional[float] = None, K: bool = False, N: bool = False,
            extra_args: Optional[Sequence[str]] = None, isolated: bool = True,
            timeout: Optional[float] = None) -> Path:

        """
        -H (default false)   Use Hankel function not Bessel
        -A arg (default arg=3.0) value of kr where Hn(kr) replaces
                     Jn(kr) in integration - only used when -H is used
        -K      (default Futterman) use Kjartansson Causal Q
        -N      (default causal) use non-causal Q
        The following govern wavefield at source. The default is the entire wavefield
        -SU      (default whole wavefield) Compute only upgoing                wavefield from the source
        -SD      (default whole wavefield) Compute only downgoing                wavefield from the source
        -SPUP  Include upward P at source
        -SSUP  Include upward S at source
        -SPDN  Include downward P at source
        -SSDN  Include downward S at source
         The following govern wavefield at receiver. The default is the entire wavefield
        -RD    Only downgoing waves at receiver
        -RU    Only upgoing waves at receiver
        -RPUP  Include upward P at receiver
        -RSUP  Include upward S at receiver
        -RPDN  Include downward P at receiver
        -RSDN  Include downward S at receiver
         -?                   Display this usage message
         -h                   Display this usage message

        isolated (default True): run the Fortran in a child Python process.
            hspec96 is a Fortran program: on bad input it calls STOP, which
            would terminate the calling interpreter (e.g. a SurfQuake
            session) without a Python exception.  Isolated, a failure raises
            HSpec96Error with hspec96's console output.  isolated=False runs
            it in this process, as the original implementation did.
        timeout: seconds before an isolated run is killed.
        """

        self.workdir.mkdir(parents=True, exist_ok=True)
        if not (self.workdir / "hspec96.dat").exists():
            raise RuntimeError("Control file hspec96.dat does not exist (run prepare first).")

        args: List[str] = ["hspec96"]
        if hankel:
            args.append("-H")
            if A is not None:
                args += ["-A", str(float(A))]
        if K:
            args.append("-K")
        if N:
            args.append("-N")
        if extra_args:
            args.extend(list(extra_args))

        if not has_hspec96():
            raise HSpec96Error(
                "The hspec96 Fortran kernel (fk_synthetics._hspec96) is not built. "
                "Install a Fortran compiler (e.g. gfortran) and reinstall fk-synthetics.")

        for name in _HSPEC96_SCRATCH:
            try:
                (self.workdir / name).unlink()
            except FileNotFoundError:
                pass

        if isolated:
            env = dict(os.environ)
            env["CPS_ARGV"] = " ".join(args)
            # stdout is not captured: hspec96 prints to the screen as usual
            proc = subprocess.run(
                [sys.executable, "-m", "fk_synthetics._hspec96_worker"],
                cwd=str(self.workdir.resolve()), env=env, timeout=timeout)
            out = self.workdir / "hspec96.grn"
            if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
                raise HSpec96Error(
                    f"hspec96 failed (exit code {proc.returncode}) in {self.workdir}; "
                    f"see its messages above")
            return out

        with _pushd(self.workdir), _cps_argv(args):
            hspec = _load_fortran()
            hspec.hspec96_main()

        out = self.workdir / "hspec96.grn"
        if not out.exists():
            raise HSpec96Error("hspec96 did not create hspec96.grn")
        return out

    @staticmethod
    def _write_distance_file(distances, path):
        if len(distances) > 0 and isinstance(distances[0], list):
            raise TypeError("distances must be a sequence of DistanceSpec, not a nested list. "
                            "Use distances=make_distances(...), not distances=[make_distances(...)]")

        lines = []
        for d in distances:
            lines.append(
                f"{d.dist_km:10.4f} {d.dt_s:10.4f} {int(d.npts):6d} {d.t0_s:10.4f} {d.vred_km_s:10.4f}"
            )
        path.write_text("\n".join(lines) + "\n")


    @staticmethod
    def _write_depth_file(depths: DepthInput, path: Path) -> None:
        if depths is None:
            raise ValueError("depths must not be None")

        # Heuristic: if first element is a float → treat as explicit list
        first = next(iter(depths), None)
        if first is None:
            raise ValueError("depths cannot be empty")

        if isinstance(first, (int, float)):
            vals = [float(x) for x in depths]  # type: ignore[arg-type]
        else:
            vals = _expand_depths(depths)  # type: ignore[arg-type]

        # Optional: de-duplicate and sort
        vals = sorted(set(round(v, 6) for v in vals))

        path.write_text("\n".join(f"{v:.6f}" for v in vals) + "\n")
