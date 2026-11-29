#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
wiener_filter: SAC WIENER adaptive prediction-error filter (processing_methods.wiener)
"""
from datetime import datetime
from surfquakecore.data_processing.validators.utils import require_keys, require_type


def _number(value):
    """int or float, but not bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_wiener(config):
    require_keys(config, ['window_start', 'window_end'])
    for key in ('window_start', 'window_end'):
        if not (_number(config[key]) or isinstance(config[key], datetime)):
            raise ValueError(f"Key '{key}' must be seconds from the trace start (number) "
                             f"or a date-time, got {type(config[key]).__name__}")

    if "ncoeff" in config:
        require_type(config, "ncoeff", int)
        if isinstance(config["ncoeff"], bool) or not 2 <= config["ncoeff"] <= 100:
            raise ValueError("Key 'ncoeff' must be an integer between 2 and 100")

    # mu / epsilon: 'off', 'on' or a number
    for key in ("mu", "epsilon"):
        if key in config:
            value = config[key]
            if not (_number(value) or (isinstance(value, str) and value.lower() in ("on", "off"))):
                raise ValueError(f"Key '{key}' must be 'on', 'off' or a number, got {value!r}")

    if "update" in config and config["update"] not in ("sac", "lms"):
        raise ValueError("Key 'update' must be 'sac' or 'lms'")

    return True