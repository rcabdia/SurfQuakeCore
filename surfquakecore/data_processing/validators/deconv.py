from surfquakecore.data_processing.validators.utils import require_keys, require_type


def validate_deconv(config):
    require_keys(config, ['reference_idx'])
    # reference: index (int) or trace id "NET.STA.LOC.CHA" (str)
    require_type(config, "reference_idx", (int, str))
    if isinstance(config["reference_idx"], bool):
        raise ValueError("Key 'reference_idx' must be an int index or a trace id string, got bool")

    if "water_level" in config.keys():
        require_type(config, "water_level", float)

    if "normalize" in config.keys():
        require_type(config, "normalize", bool)

    if "trim" in config.keys():
        require_type(config, "trim", bool)

    if "gaussian_filter" in config.keys():
        require_type(config, "gaussian_filter", float)