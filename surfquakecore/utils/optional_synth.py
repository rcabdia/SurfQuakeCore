"""
Optional access to fk-synthetics (CPS hprep96 / hspec96 / hpulse96 / fmech96).

    from surfquakecore.utils.optional_synth import HAS_SYNTH, require_synth
    fk = require_synth()      # raises a helpful ImportError if missing
    from fk_synthetics.runner import HSpec96, DistanceSpec
"""

try:
    import fk_synthetics as _fk
    HAS_SYNTH = True
    HAS_HSPEC96 = bool(_fk.HAS_HSPEC96)
except ImportError:  # optional package not installed
    _fk = None
    HAS_SYNTH = False
    HAS_HSPEC96 = False

_MSG = ("This feature needs the optional package 'fk-synthetics'. Install it with "
        "'pip install surfquake[synth]' (or 'pip install ./fk-synthetics' from the "
        "SurfQuakeCore repository). A Fortran compiler (gfortran) is needed to build "
        "its hspec96 kernel.")


def require_synth(kernel: bool = True):
    """Return the fk_synthetics module or raise ImportError with install hints.

    kernel=True also requires the compiled hspec96 Fortran kernel."""
    if _fk is None:
        raise ImportError(_MSG)
    if kernel and not HAS_HSPEC96:
        raise ImportError(
            "fk-synthetics is installed but its hspec96 Fortran kernel was not built. "
            "Install gfortran and reinstall fk-synthetics.")
    return _fk
