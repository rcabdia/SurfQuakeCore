#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
cross_correlate
"""
from surfquakecore.data_processing.validators.constants import CROSS_CORRELATE_MODE
from surfquakecore.data_processing.validators.utils import require_keys, require_type, optional_type


def validate_cross_correlate(config):
    require_keys(config, ['mode'])
    if config['mode'] not in CROSS_CORRELATE_MODE:
        raise ValueError(f"Unsupported integrate method: {config['mode']}")

    require_type(config, "normalize", str)
    # reference: index (int) or trace id "NET.STA.LOC.CHA" (str); "reference" is an alias
    for key in ("reference_idx", "reference"):
        optional_type(config, key, (int, str))
        if isinstance(config.get(key), bool):
            raise ValueError(f"Key '{key}' must be an int index or a trace id string, got bool")
    require_type(config, "trim", bool)

