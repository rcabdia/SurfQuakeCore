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
    - Takeoff angles: if the event comes from a NonLinLoc .hyp file, the
      per-station takeoff angle (column RDip) can be given with
      set_hyp_takeoff_angles(); it replaces the angle computed from iasp91
      (or from vp_tt/vs_tt). Travel/arrival times are NOT affected: they
      keep the original logic (picks validated against the theoretical time).
      Without hyp angles (events file, station/phase missing) nothing changes.
"""
import contextlib
import logging
import warnings
from math import asin, degrees
from obspy.taup import TauPyModel
model = TauPyModel(model='iasp91')
logger = logging.getLogger(__name__.rsplit('.', maxsplit=1)[-1])

# Takeoff angles of the event being processed, from the NonLinLoc .hyp:
#   {(station_code, 'P' or 'S'): takeoff angle in degrees (0 down, 180 up)}
# Set by Automag before each event and cleared afterwards.
_HYP_TAKEOFF = {}


def set_hyp_takeoff_angles(angles):
    """Takeoff angles (NonLinLoc RDip) for the event about to be processed."""
    _HYP_TAKEOFF.clear()
    _HYP_TAKEOFF.update(angles or {})


def clear_hyp_takeoff_angles():
    _HYP_TAKEOFF.clear()


def _wave_arrival_vel(trace, vel):
    """Travel time and takeoff angle using a constant velocity (in km/s)."""
    if vel is None:
        raise RuntimeError
    travel_time = trace.stats.hypo_dist / vel
    takeoff_angle = degrees(asin(trace.stats.epi_dist / trace.stats.hypo_dist))
    # takeoff angle is 180° upwards and 0° downwards
    takeoff_angle = 180. - takeoff_angle
    return travel_time, takeoff_angle


def _wave_arrival_taup(trace, phase):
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
            arrivals = model.get_travel_times(**kwargs)
        except Exception:
            kwargs['source_depth_in_km'] = 0.
            arrivals = model.get_travel_times(**kwargs)
        for w in warns:
            message = str(w.message)
            # Ignore a specific obspy.taup warning we do not care about
            if '#2280' in message:
                continue
            logger.warning(message)
    # get first arrival
    first_arrival = sorted(arrivals, key=lambda a: a.time)[0]
    travel_time = first_arrival.time
    takeoff_angle = first_arrival.takeoff_angle
    return travel_time, takeoff_angle


def _wave_arrival(trace, phase, config):
    """Get travel time and takeoff angle."""
    vel = {'P': config.vp_tt, 'S': config.vs_tt}
    with contextlib.suppress(RuntimeError):
        travel_time, takeoff_angle =\
            _wave_arrival_vel(trace, vel[phase])
        method = f'constant V{phase.lower()}: {vel[phase]:.1f} km/s'
        return travel_time, takeoff_angle, method
    # if _wave_arrival_taup() fails, it will raise a RuntimeError
    travel_time, takeoff_angle = _wave_arrival_taup(trace, phase)
    method = 'global velocity model (iasp91)'
    # make sure returned values are float
    return float(travel_time), float(takeoff_angle), method


def _validate_pick(pick, theo_pick_time, tolerance, trace_id):
    """Check if a pick is valid, i.e., close enough to theoretical one."""
    if theo_pick_time is None:
        return True
    delta_t = pick.time - theo_pick_time
    if abs(delta_t) > tolerance:  # seconds
        logger.warning(
            f'{trace_id}: measured {pick.phase} pick time - theoretical time '
            f'= {delta_t:.1f} s, above tolerance of {tolerance:.1f} s')
        return False
    return True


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


def _find_picks(trace, phase, theo_pick_time, tolerance):
    """Search for valid picks in trace stats. Return pick time if found."""
    for pick in (p for p in trace.stats.picks if p.phase.upper() == phase):
        if _validate_pick(pick, theo_pick_time, tolerance, trace.id):
            trace.stats.arrivals[phase] = (phase, pick.time)
            return pick.time
    return None


def add_arrival_to_trace(trace, phase, config):
    """
    Add arrival time, travel time and takeoff angle to trace for the
    given phase.

    Uses the theoretical arrival time if no pick is available
    or if the pick is too different from the theoretical arrival.
    """
    tolerance = (
        config.p_arrival_tolerance
        if phase == 'P' else
        config.s_arrival_tolerance
    )
    trst = trace.stats
    # Always compute travel_time and takeoff_angle (no cache, see header)
    travel_time, takeoff_angle, method = _wave_arrival(trace, phase, config)
    hyp_angle = _HYP_TAKEOFF.get((trace.stats.station, phase))
    if hyp_angle is not None:
        takeoff_angle = float(hyp_angle)
        takeoff_method = 'NonLinLoc hyp (RDip)'
    else:
        takeoff_method = method
    theo_pick_time = _get_theo_pick_time(trace, travel_time)
    pick_time = _find_picks(trace, phase, theo_pick_time, tolerance)
    if pick_time is not None:
        logger.info(f'{trace.id}: found {phase} pick')
        travel_time = \
            _travel_time_from_pick(trace, pick_time) or travel_time
        pick_phase = phase
    else:
        logger.info(f'{trace.id}: no {phase} pick found')
        if theo_pick_time is None:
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
