# -*- coding: utf-8 -*-
# SPDX-License-Identifier: CECILL-2.1
"""
Arrival time calculation for sourcespec.

:copyright:
    2012-2024 Claudio Satriano <satriano@ipgp.fr>
:license:
    CeCILL Free Software License Agreement v2.1
    (http://www.cecill.info/licences.en.html)

Modified for SurfQuakeCore (Roberto Cabieces), derived from SourceSpec 1.8:
    - NonLinLoc grid support removed (as in the previous SurfQuakeCore copy).
    - No arrival cache: upstream caches arrivals by "<trace id>_<phase>",
      so a second event recorded at the same station would silently reuse
      the arrival times of the first one.
    - NonLinLoc .hyp information per pick (set_hyp_picks()): residual (Res),
      weight (Weight), takeoff angle (RDip) and station distance (SDist),
      keyed by (station, 'P'|'S', pick_key(time)). Empty for an events file.
    - Pick criteria (see _validate_pick and _find_picks):
        * a pick is ignored if its NonLinLoc weight is 0 (not used by
          NonLinLoc), if |Res| > p/s_arrival_tolerance, or if it is not
          physical (before the origin time, S at/before the P arrival);
        * among the valid picks of a phase (P read on several components,
          Pg and Pn, ...) the one with the smallest |Res| wins; without
          residuals, the one closest to the theoretical time;
        * with no valid pick the theoretical arrival is used, EXCEPT when the
          phase used for the inversion (config.wave_type) only has picks of
          weight 0: then the trace is skipped (NonLinLoc rejected that phase).
      Upstream SourceSpec rejects any pick farther than p/s_arrival_tolerance
      from the iasp91 time, which discarded good local/regional picks.
    - Takeoff angle: the RDip of the pick that sets the arrival; with no
      valid pick or no reliable RDip (RQual 0), the angle of the model.
    - Theoretical times and angles: constant vp_tt/vs_tt if set in the config,
      else the local layered model given to Automag (set_local_taup_model()),
      else iasp91.
    - Every arrival decision is stored (get_pick_log()) so that Automag writes
      a table of the picks used per event.
"""
import contextlib
import logging
import warnings
from math import asin, degrees
from obspy.taup import TauPyModel
model = TauPyModel(model='iasp91')
logger = logging.getLogger(__name__.rsplit('.', maxsplit=1)[-1])

# Optional local model (TauPyModel built from the layered earth model) and its name
_LOCAL_MODEL = {'model': None, 'name': None}


def set_local_taup_model(taup_model, name='local layered model'):
    """Use this TauPyModel for theoretical times and angles (None -> iasp91)."""
    _LOCAL_MODEL['model'] = taup_model
    _LOCAL_MODEL['name'] = name if taup_model is not None else None


# NonLinLoc .hyp information of every pick of the event being processed:
#   {(station_code, 'P' or 'S', pick_key(time)):
#       {'res': s or None, 'weight': float or None,
#        'takeoff': deg (0 down, 180 up) or None, 'dist_km': km or None}}
# Set by Automag before each event and cleared afterwards (empty for an events file).
_HYP_PICKS = {}

# Arrival decisions of the event being processed: {(trace id, phase): row dict}
_PICK_LOG = {}


def pick_key(time):
    """Key of a pick by its time, to the millisecond (the .hyp gives 1e-4 s)."""
    return f"{float(time.timestamp):.3f}"


def set_hyp_picks(hyp_picks):
    """NonLinLoc information per pick for the event about to be processed."""
    _HYP_PICKS.clear()
    _HYP_PICKS.update(hyp_picks or {})
    _PICK_LOG.clear()


def clear_hyp_picks():
    _HYP_PICKS.clear()
    _PICK_LOG.clear()


def get_pick_log():
    """Rows (dicts) describing the arrival used for every trace and phase."""
    return list(_PICK_LOG.values())


def get_hyp_pick_info(station, phase, pick_time):
    """NonLinLoc information of one pick ({} if the pick is not in the .hyp)."""
    return _HYP_PICKS.get((station, phase, pick_key(pick_time)), {})


def _hyp_info(trace, phase, pick_time):
    return get_hyp_pick_info(trace.stats.station, phase, pick_time)


def _wave_arrival_vel(trace, vel):
    """Travel time and takeoff angle using a constant velocity (in km/s)."""
    if vel is None:
        raise RuntimeError
    travel_time = trace.stats.hypo_dist / vel
    takeoff_angle = degrees(asin(trace.stats.epi_dist / trace.stats.hypo_dist))
    # takeoff angle is 180° upwards and 0° downwards
    takeoff_angle = 180. - takeoff_angle
    return travel_time, takeoff_angle


def _wave_arrival_taup(trace, phase, taup_model):
    """Travel time and takeoff angle using taup."""
    phase_list = [phase.lower(), phase]
    hypo_depth = trace.stats.event.hypocenter.depth.value_in_km
    # taup does not accept sources above the surface (e.g. NonLinLoc depths < 0,
    # measured from sea level). Use 0 km for the taup call only.
    # Never overwrite trace.stats.event.hypocenter.depth here: the event object
    # is shared by all the traces, and upstream SourceSpec 1.8 replaced the
    # SSPDepth object with a float, so every following trace failed with
    # "'float' object has no attribute 'value_in_km'" -> "No traces left!".
    kwargs = {
        'source_depth_in_km': max(hypo_depth, 0.),
        'distance_in_degree': trace.stats.gcarc,
        'phase_list': phase_list
    }
    with warnings.catch_warnings(record=True) as warns:
        try:
            arrivals = taup_model.get_travel_times(**kwargs)
        except Exception:
            kwargs['source_depth_in_km'] = 0.
            arrivals = taup_model.get_travel_times(**kwargs)
        for w in warns:
            message = str(w.message)
            # Ignore a specific obspy.taup warning we do not care about
            if '#2280' in message:
                continue
            logger.warning(message)
    if not arrivals:
        raise RuntimeError(f'{trace.id}: no {phase} arrival from the TauP model')
    # get first arrival
    first_arrival = sorted(arrivals, key=lambda a: a.time)[0]
    travel_time = first_arrival.time
    takeoff_angle = first_arrival.takeoff_angle
    return travel_time, takeoff_angle


def _wave_arrival(trace, phase, config):
    """Get travel time and takeoff angle: vp_tt/vs_tt, else local model, else iasp91."""
    vel = {'P': config.vp_tt, 'S': config.vs_tt}
    with contextlib.suppress(RuntimeError):
        travel_time, takeoff_angle =\
            _wave_arrival_vel(trace, vel[phase])
        method = f'constant V{phase.lower()}: {vel[phase]:.1f} km/s'
        return travel_time, takeoff_angle, method
    if _LOCAL_MODEL['model'] is not None:
        try:
            travel_time, takeoff_angle = _wave_arrival_taup(
                trace, phase, _LOCAL_MODEL['model'])
            return (float(travel_time), float(takeoff_angle),
                    _LOCAL_MODEL['name'])
        except Exception as err:
            logger.warning(
                f'{trace.id}: {phase} not computed with the local model '
                f'({err}): using iasp91')
    travel_time, takeoff_angle = _wave_arrival_taup(trace, phase, model)
    method = 'global velocity model (iasp91)'
    # make sure returned values are float
    return float(travel_time), float(takeoff_angle), method


def _validate_pick(trace, pick, phase, tolerance):
    """Return None if the pick can be used, otherwise the reason to reject it.

    A pick of the event file is rejected if:
      - NonLinLoc gave it weight 0 (it was not used for the location),
      - its NonLinLoc residual |Res| is above the tolerance
        (p/s_arrival_tolerance of the config file),
      - it is not physical: before the origin time, or an S pick at/before the
        P arrival of the trace (picked or theoretical, P is always done first).
    Note: NonLinLoc's Res already includes the station corrections (Tcorr).
    """
    info = _hyp_info(trace, phase, pick.time)
    weight = info.get('weight')
    if weight is not None and weight <= 0.:
        return 'NonLinLoc weight 0'
    res = info.get('res')
    if res is not None and abs(res) > tolerance:
        return f'|Res| {abs(res):.2f} s > {tolerance:.1f} s'
    origin_time = trace.stats.event.hypocenter.origin_time
    if origin_time is not None and pick.time <= origin_time:
        return 'before the origin time'
    if phase == 'S' and 'P' in trace.stats.arrivals:
        p_time = trace.stats.arrivals['P'][1]
        if pick.time <= p_time:
            return (f'{pick.time - p_time:.1f} s before the P arrival '
                    f'({trace.stats.arrivals["P"][0]})')
    return None


def _find_picks(trace, phase, theo_pick_time, tolerance):
    """Choose the pick of `phase` for this trace.

    :return: (pick or None, rejected, only_zero_weight)
        rejected: list of 'time reason' strings of the picks not used.
        only_zero_weight: True if the phase has picks and all of them have
        NonLinLoc weight 0.
    """
    candidates = [p for p in trace.stats.picks
                  if (p.phase or '').upper() == phase]
    # identical picks (same time, e.g. copied to the three components) only once
    unique = {}
    for p in candidates:
        unique.setdefault(pick_key(p.time), p)
    candidates = list(unique.values())
    valid, rejected = [], []
    for p in candidates:
        reason = _validate_pick(trace, p, phase, tolerance)
        if reason is None:
            valid.append(p)
        else:
            rejected.append(f'{p.time} {reason}')
            logger.warning(f'{trace.id}: {phase} pick at {p.time} ignored: {reason}')
    only_zero_weight = bool(candidates) and all(
        (_hyp_info(trace, phase, p.time).get('weight') is not None and
         _hyp_info(trace, phase, p.time)['weight'] <= 0.)
        for p in candidates)
    if not valid:
        return None, rejected, only_zero_weight
    with_res = [p for p in valid
                if _hyp_info(trace, phase, p.time).get('res') is not None]
    if with_res:
        # local model of the location leads: smallest NonLinLoc residual
        pick = min(with_res, key=lambda p: abs(_hyp_info(trace, phase, p.time)['res']))
    elif theo_pick_time is not None:
        pick = min(valid, key=lambda p: abs(p.time - theo_pick_time))
        delta_t = pick.time - theo_pick_time
        if abs(delta_t) > tolerance:
            # no NonLinLoc residual to judge it (e.g. QuakeML without arrivals): only warn
            logger.warning(
                f'{trace.id}: {phase} pick - theoretical time = {delta_t:.1f} s '
                f'(above {tolerance:.1f} s): pick used anyway')
    else:
        pick = min(valid, key=lambda p: p.time)
    for p in valid:
        if p is not pick:
            rejected.append(f'{p.time} valid, not chosen')
    trace.stats.arrivals[phase] = (phase, pick.time)
    return pick, rejected, False


def _inverted_phase(config):
    """'P' or 'S': phase whose spectra are inverted (config.wave_type: P, S, SV, SH)."""
    wave_type = (getattr(config, 'wave_type', None) or 'S').upper()
    return 'P' if wave_type.startswith('P') else 'S'


def _log(trace, phase, row):
    base = {'trace_id': trace.id, 'phase': phase}
    base.update(row)
    _PICK_LOG[(trace.id, phase)] = base


def add_arrival_to_trace(trace, phase, config):
    """
    Add arrival time, travel time and takeoff angle to trace for the
    given phase.

    Uses the pick of the event file whenever there is a valid one (see
    _find_picks); the theoretical arrival time only if there is none.
    """
    tolerance = (
        config.p_arrival_tolerance
        if phase == 'P' else
        config.s_arrival_tolerance
    )
    trst = trace.stats
    # Always compute travel_time and takeoff_angle (no cache, see header)
    travel_time, takeoff_angle, method = _wave_arrival(trace, phase, config)
    takeoff_method = method
    theo_pick_time = _get_theo_pick_time(trace, travel_time)
    pick, rejected, only_zero_weight = _find_picks(
        trace, phase, theo_pick_time, tolerance)
    info = {}
    if pick is not None:
        pick_time = pick.time
        logger.info(f'{trace.id}: found {phase} pick')
        travel_time = \
            _travel_time_from_pick(trace, pick_time) or travel_time
        pick_phase = phase
        # NonLinLoc RDip of the very pick that sets the arrival
        info = _hyp_info(trace, phase, pick_time)
        if info.get('takeoff') is not None:
            takeoff_angle = float(info['takeoff'])
            takeoff_method = 'NonLinLoc hyp (RDip)'
    else:
        if only_zero_weight and phase == _inverted_phase(config):
            _log(trace, phase, {'status': 'skipped', 'arrival': 'none',
                                'note': 'only picks with NonLinLoc weight 0',
                                'rejected': '; '.join(rejected)})
            # process_traces catches it and skips this trace id
            raise ValueError(
                f'{trace.id}: all {phase} picks have NonLinLoc weight 0 '
                f'and {phase} is the inverted wave type: station not used')
        logger.info(f'{trace.id}: no {phase} pick found')
        if theo_pick_time is None:
            _log(trace, phase, {'status': 'skipped', 'arrival': 'none',
                                'note': 'no theoretical time',
                                'rejected': '; '.join(rejected)})
            raise ValueError(
                f'{trace.id}: no theoretical {phase} pick time available')
        logger.info(
            f'{trace.id}: using theoretical {phase} pick from {method}')
        pick_time = theo_pick_time
        pick_phase = f'{phase}theo'
    if config.rp_from_focal_mechanism:
        logger.info(
            f'{trace.id}: {phase} takeoff angle: {takeoff_angle:.1f} '
            f'computed from {takeoff_method}')
    trst.arrivals[phase] = (pick_phase, pick_time)
    trst.travel_times[phase] = travel_time
    trst.takeoff_angles[phase] = takeoff_angle
    _log(trace, phase, {
        'status': 'used',
        'arrival': 'pick' if pick is not None else 'theoretical',
        'arrival_time': str(pick_time),
        'travel_time_s': round(float(travel_time), 3),
        'theoretical_time': str(theo_pick_time) if theo_pick_time is not None else '',
        'model': method,
        'nll_res_s': info.get('res', ''),
        'nll_weight': info.get('weight', ''),
        'takeoff_deg': round(float(takeoff_angle), 2),
        'takeoff_source': takeoff_method,
        'note': '',
        'rejected': '; '.join(rejected),
    })


def _get_theo_pick_time(trace, travel_time):
    if trace.stats.event.hypocenter.origin_time is None:
        msg = (
            f'{trace.id}: hypocenter origin time not set: '
            'unable to compute theoretical pick time')
        if msg not in _get_theo_pick_time.msg_cache:
            _get_theo_pick_time.msg_cache.append(msg)
            logger.warning(msg)
        return None
    return trace.stats.event.hypocenter.origin_time + travel_time
_get_theo_pick_time.msg_cache = [] # noqa


def _travel_time_from_pick(trace, pick_time):
    try:
        travel_time = pick_time - trace.stats.event.hypocenter.origin_time
    except TypeError:
        travel_time = None
    return travel_time
