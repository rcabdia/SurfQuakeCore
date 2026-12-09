"""fk_synthetics: Python wrapper around CPS hprep96/hspec96 via f2py.
This package intentionally keeps the original Fortran logic intact.

``HAS_HSPEC96`` is False when the optional Fortran kernel was not built
(no Fortran compiler at install time); everything else still works.
"""

from .model import read_layered_model
from .runner import (HSpec96, HSpec96Error, DistanceSpec, SourceDepths,
                     ReceiverDepths, make_distances, has_hspec96)

HAS_HSPEC96 = has_hspec96()

__version__ = "0.1.2"

__all__ = ["read_layered_model", "HSpec96", "HSpec96Error", "DistanceSpec",
           "SourceDepths", "ReceiverDepths", "make_distances", "has_hspec96",
           "HAS_HSPEC96"]
