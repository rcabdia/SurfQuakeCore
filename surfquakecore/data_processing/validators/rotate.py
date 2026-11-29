#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rotate components
"""

from surfquakecore.data_processing.validators.utils import require_keys, require_type, optional_type
from surfquakecore.data_processing.validators.constants import ROTATE_METHODS, ROTATE_TYPES

def validate_rotate(config):
    LQT_rotate = ['ZNE->LQT', 'LQT->ZNE']

    require_keys(config, ['type'])
    type = config['type']
    if type not in ROTATE_TYPES:
        raise ValueError(f"Unsupported rotate type: '{type}'")

    # orient the sensors with the azimuth/dip of the inventory (default True)
    optional_type(config, 'use_inventory', bool)

    # '->ZNE' only uses the inventory: no angles, no method
    if type == '->ZNE':
        return True

    require_keys(config, ['method']) # not required rotate angle
    method = config['method']
    if method not in ROTATE_METHODS:
        raise ValueError(f"Unsupported rotate method: '{method}'")

    if method == 'FREE':
        require_keys(config, ['angle'])
        require_type(config, 'angle', float)
        if type in LQT_rotate:
            require_keys(config, ['inclination'])
            require_type(config, 'inclination', float)

    return True