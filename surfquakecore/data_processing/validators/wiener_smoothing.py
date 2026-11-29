#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
wiener_smoothing: adaptive (local) Wiener noise filter, scipy (processing_methods.wiener_smoothing)
"""
from surfquakecore.data_processing.validators.utils import require_keys


def validate_wiener_smoothing(config):
    require_keys(config, ['time_window', 'noise_power'])
    for key in ('time_window', 'noise_power'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"Key '{key}' must be a number >= 0 (0 = default/estimated), got {value!r}")
    return True