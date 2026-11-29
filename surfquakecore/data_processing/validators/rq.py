#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rq (SAC RQ: remove the seismic Q factor)
"""
from surfquakecore.data_processing.validators.utils import optional_type


def validate_rq(config):
    for key in ("q", "c", "eta", "fref"):
        optional_type(config, key, (int, float))
    for key in ("fmax", "max_gain"):
        if config.get(key) is not None:
            optional_type(config, key, (int, float))

    if "r" in config:
        r = config["r"]
        if isinstance(r, str):
            if r.lower() != "header":
                raise ValueError("rq: 'r' must be a distance in km or 'header'")
        elif not isinstance(r, (int, float)) or r < 0:
            raise ValueError("rq: 'r' must be >= 0 (km) or 'header'")

    if config.get("q", 1.0) <= 0:
        raise ValueError("rq: 'q' must be > 0")
    if config.get("c", 1.0) <= 0:
        raise ValueError("rq: 'c' must be > 0")
    if not 0.0 <= config.get("eta", 0.0) < 1.0:
        raise ValueError("rq: 'eta' must be in [0, 1)")
    if config.get("fref", 1.0) <= 0:
        raise ValueError("rq: 'fref' must be > 0")
    if config.get("fmax") is not None and config["fmax"] <= 0:
        raise ValueError("rq: 'fmax' must be > 0")
    if config.get("max_gain") is not None and config["max_gain"] < 1:
        raise ValueError("rq: 'max_gain' must be >= 1")
    return True