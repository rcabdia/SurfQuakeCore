#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dop_filter: Degree-Of-Polarization filter of 3-component streams
"""

from surfquakecore.data_processing.validators.utils import require_keys, require_type, optional_type

DOP_FILTER_MODES = ["rayleigh", "elliptical", "linear"]
DOP_FILTER_INVERSE = ["local", "stockwell"]


def validate_dop_filter(config):
    require_keys(config, ['fmin', 'fmax'])
    require_type(config, 'fmin', (int, float))
    require_type(config, 'fmax', (int, float))
    if not 0 <= config['fmin'] < config['fmax']:
        raise ValueError("'fmin' must be >= 0 and smaller than 'fmax'")

    for key in ('cycle', 'wlenf', 'pow', 'ell', 'zdeg', 'wdeg', 'BB', 'power', 'dop_min', 'taper'):
        optional_type(config, key, (int, float))
    for key in ('nfreq', 'wlen', 'nflen'):
        optional_type(config, key, int)
    for key in ('flog', 'ave', 'use_inventory', 'keep_others'):
        optional_type(config, key, bool)
    optional_type(config, 'mode', str)
    optional_type(config, 'inverse', str)

    if config.get('mode', 'elliptical') not in DOP_FILTER_MODES:
        raise ValueError(f"'mode' must be one of {DOP_FILTER_MODES}")
    if config.get('inverse', 'local') not in DOP_FILTER_INVERSE:
        raise ValueError(f"'inverse' must be one of {DOP_FILTER_INVERSE}")
    if config.get('flog', False) and config['fmin'] <= 0:
        raise ValueError("'flog' needs 'fmin' > 0")
    if config.get('cycle', 3.0) <= 0:
        raise ValueError("'cycle' must be > 0")
    if not 0 <= config.get('dop_min', 0.0) < 1:
        raise ValueError("'dop_min' must be in [0, 1)")
    if not 0 <= config.get('taper', 0.1) <= 0.5:
        raise ValueError("'taper' must be in [0, 0.5]")
    if config.get('nfreq', 50) < 2 or config.get('wlen', 7) < 1 or config.get('nflen', 2) < 0:
        raise ValueError("'nfreq' >= 2, 'wlen' >= 1 and 'nflen' >= 0")
    return True
