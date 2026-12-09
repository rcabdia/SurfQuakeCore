"""
disp_tools.py

Tools around surf96.Surf96Solver for the `surfquake surfdisp` command:

    read_model96(path)            -> (LayeredModel, iflsph, title)
    make_periods(...)             -> period array
    dispersion_table(model, ...)  -> {column name: array}
    write_dispersion_csv(...)     -> CSV like
        period,phase_velocity_rayleigh,phase_velocity_love,
               group_velocity_rayleigh,group_velocity_love
    plot_dispersion(...)          -> figure (format from the file suffix, e.g. .pdf)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from surfquakecore.surf_disp.surf96 import LayeredModel, Surf96Solver

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def read_model96(path: PathLike) -> Tuple[LayeredModel, int, str]:
    """
    Read a CPS model96 file (isotropic, 1-D).

    The header (12 lines) gives the title (line 2) and FLAT / SPHERICAL EARTH
    (line 5); then one layer per line:
        H(KM) VP(KM/S) VS(KM/S) RHO(GM/CC) QP QS ETAP ETAS FREFP FREFS
    The last layer is the halfspace (its thickness is ignored).  Negative
    thicknesses (layers above the CPS reference depth) are taken as positive,
    as getmod does.  Only H, VP, VS and RHO are used for dispersion.

    Returns (model, iflsph, title) with iflsph 0 = flat, 1 = spherical.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    lines = path.read_text().splitlines()
    if len(lines) < 13 or not lines[0].strip().upper().startswith("MODEL"):
        raise ValueError(f"{path} is not a CPS model96 file (first line must start with MODEL)")

    title = lines[1].strip()
    if lines[2].strip()[:3].upper() != "ISO":
        raise ValueError(f"{path}: only ISOTROPIC models are supported")
    iflsph = 1 if lines[4].strip()[:3].upper() == "SPH" else 0

    rows = []
    for ln in lines[12:]:
        parts = ln.split()
        if not parts:
            continue
        try:
            vals = [float(v) for v in parts[:4]]
        except ValueError:
            break
        if len(vals) < 4:
            break
        rows.append(vals)
    if len(rows) < 1:
        raise ValueError(f"{path}: no layers found")

    arr = np.array(rows, dtype=float)
    h = np.abs(arr[:-1, 0])
    vp, vs, rho = arr[:, 1], arr[:, 2], arr[:, 3]
    if np.any(vs[1:] <= 0.0):
        raise ValueError(f"{path}: only the top layer may be a fluid (VS = 0)")
    return LayeredModel(h, vp, vs, rho), iflsph, title


# ---------------------------------------------------------------------------
# Periods
# ---------------------------------------------------------------------------

def make_periods(pmin: float = 1.0, pmax: float = 150.0, npts: int = 100,
                 spacing: str = "log", periods: Optional[Union[str, Sequence[float]]] = None
                 ) -> np.ndarray:
    """
    Periods (s), sorted increasing (as the solver requires).

    periods : explicit periods, as a sequence, a comma-separated string
              ("1,2,5,10") or the path of a text/CSV file whose first column
              holds the periods (a header line is skipped).
    Otherwise ``npts`` periods between pmin and pmax, log or linearly spaced.
    """
    if periods is not None:
        if isinstance(periods, str):
            p = Path(periods)
            if p.is_file():
                vals = []
                for ln in p.read_text().splitlines():
                    tok = ln.replace(",", " ").split()
                    if not tok:
                        continue
                    try:
                        vals.append(float(tok[0]))
                    except ValueError:
                        continue                       # header / comment
                out = np.array(vals, dtype=float)
            else:
                out = np.array([float(v) for v in periods.replace(" ", "").split(",") if v],
                               dtype=float)
        else:
            out = np.asarray(periods, dtype=float)
    else:
        if pmin <= 0 or pmax <= pmin or npts < 1:
            raise ValueError("need 0 < pmin < pmax and npts >= 1")
        if spacing == "log":
            out = np.geomspace(pmin, pmax, int(npts))
        elif spacing == "lin":
            out = np.linspace(pmin, pmax, int(npts))
        else:
            raise ValueError("spacing must be 'log' or 'lin'")
    out = np.unique(out)
    if out.size == 0 or np.any(out <= 0):
        raise ValueError("periods must be > 0")
    return out


# ---------------------------------------------------------------------------
# Dispersion
# ---------------------------------------------------------------------------

def _col(kind: str, wave: str, mode: int) -> str:
    name = f"{kind}_velocity_{wave}"
    return name if mode == 0 else f"{name}_mode{mode}"


def dispersion_table(model: LayeredModel, periods: np.ndarray,
                     waves: Sequence[str] = ("rayleigh", "love"),
                     nmodes: int = 1, group: bool = True, iflsph: int = 0,
                     backend: str = "auto") -> Dict[str, np.ndarray]:
    """
    Phase (and group) velocities for each wave and mode.

    Columns: period, phase_velocity_<wave>[_mode<k>] ..., then
    group_velocity_<wave>[_mode<k>] ...   (mode 0 = fundamental, no suffix).
    NaN where a mode does not exist at that period.
    """
    table: Dict[str, np.ndarray] = {"period": np.asarray(periods, dtype=float)}
    results = {}
    for wave in waves:
        res = Surf96Solver(model, iflsph, backend=backend).dispersion(
            periods, wave=wave, nmodes=nmodes, return_group=group)
        results[wave] = res
    for kind in (("phase", "group") if group else ("phase",)):
        for mode in range(nmodes):
            for wave in waves:
                table[_col(kind, wave, mode)] = results[wave][kind][mode]
    return table


def write_dispersion_csv(table: Dict[str, np.ndarray], out: PathLike,
                         digits: int = 5) -> Path:
    """Write the table as CSV (values with ``digits`` significant digits, NaN as 'nan')."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(table)
    n = table["period"].size
    with open(out, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(n):
            row = []
            for c in cols:
                v = float(table[c][i])
                row.append("nan" if not np.isfinite(v) else f"{v:.{digits}g}")
            fh.write(",".join(row) + "\n")
    return out


def plot_dispersion(table: Dict[str, np.ndarray], out_png: PathLike, title: str = "") -> Path:
    """Phase and (if present) group velocity against period, log period axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per = table["period"]
    has_group = any(c.startswith("group_") for c in table)
    fig, axes = plt.subplots(1, 2 if has_group else 1, figsize=(10 if has_group else 5.5, 4.2),
                             sharex=True, squeeze=False)
    colors = {"rayleigh": "#1f77b4", "love": "#d62728"}
    for ax, kind in zip(axes[0], ("phase", "group")):
        for c in table:
            if not c.startswith(kind + "_"):
                continue
            wave = "rayleigh" if "rayleigh" in c else "love"
            mode = int(c.rsplit("_mode", 1)[1]) if "_mode" in c else 0
            ax.plot(per, table[c], color=colors[wave], lw=1.6 if mode == 0 else 1.0,
                    ls="-" if mode == 0 else "--",
                    label=f"{wave.capitalize()}" + (f" mode {mode}" if mode else ""))
        ax.set_xscale("log")
        ax.set_xlabel("Period (s)")
        ax.set_ylabel(f"{kind.capitalize()} velocity (km/s)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    out_png = Path(out_png)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
