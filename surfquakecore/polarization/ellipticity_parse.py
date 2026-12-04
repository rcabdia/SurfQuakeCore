#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: polarization/ellipticity_parse.py
# Program: surfQuake & ISP
# Purpose: Load the Ellipticity (DOP-E) config file
# --------------------------------------------------------------------

from dataclasses import fields

from surfquakecore.polarization.structures import (EllipticityConfig, EllipticityBand, DOP,
                                                   EllipticityPreprocess, EllipticityOutput)
from surfquakecore.utils import Cast
from surfquakecore.utils.configuration_utils import parse_configuration_file


def _section(ini, name, cls, required=()):
    """Fill dataclass `cls` from section `name`: missing keys take the dataclass default."""
    if name not in ini:
        if required:
            raise ValueError(f"Ellipticity config: missing section [{name}]")
        return cls()
    sec = ini[name]
    missing = [k for k in required if k not in sec]
    if missing:
        raise ValueError(f"Ellipticity config: [{name}] needs {', '.join(missing)}")
    known = {f.name: f.type for f in fields(cls)}
    unknown = [k for k in sec if k not in known]
    if unknown:
        raise ValueError(f"Ellipticity config: unknown keys in [{name}]: {', '.join(unknown)}")
    return cls(**{k: Cast(sec[k], known[k]) for k in sec})


def load_ellipticity_configuration(config_file: str) -> EllipticityConfig:
    """
    Load the ellipticity configuration from a .ini file.

    .ini example:
        [Band]
        f1 = 0.02
        f2 = 0.2
        nfreq = 30
        flog = True
        dopm = 0.8

        [DOP]
        cycle = 3
        wlen = auto

        [Preprocess]
        remove_response = True
        units = VEL

    Only [Band] (f1, f2) is required; every other key / section takes its default.
    """
    ini = parse_configuration_file(config_file)
    return EllipticityConfig(
        band=_section(ini, "Band", EllipticityBand, required=("f1", "f2")),
        dop=_section(ini, "DOP", DOP),
        preprocess=_section(ini, "Preprocess", EllipticityPreprocess),
        output=_section(ini, "Output", EllipticityOutput))
