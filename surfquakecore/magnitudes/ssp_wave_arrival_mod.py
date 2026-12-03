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
      per-pick takeoff angle (column RDip) can be given with
      set_hyp_takeoff_angles(); the angle of the pick chosen for the arrival
      replaces the one computed from iasp91 (or from vp_tt/vs_tt). With no
      valid pick (theoretical arrival), no hyp angles (events file) or no
      reliable RDip (RQual 0) the global-model angle is kept.
    - Picks: the P/S picks of the event file are used (upstream rejects them
      when farther than p/s_arrival_tolerance from the iasp91 time, which
      discarded good local/regional picks, mostly S). A pick is ignored only if
      its NonLinLoc residual |Res| > p/s_arrival_tolerance (set with
      set_hyp_pick_residuals()) or it is not physical (before the origin time,
      S before P). Theoretical times are used when there is no valid pick
      (e.g. events file, which has no picks).
    - Zero weight: a station with any P or S pick of weight 0 in the NonLinLoc
      .hyp (set_hyp_zero_weight_stations()) is not used: add_arrival_to_trace
      raises and process_traces skips its traces.
"""
import contextlib
import logging
import warnings
from math import asin, degrees
from obspy.taup import TauPyModel
model = TauPyModel(model='iasp91')
logger = logging.getLogger(__name__.rsplit('.', maxsplit=1)[-1])

# Takeoff angles of the event being processed, from the NonLinLoc .hyp:
#   {(station_code, 'P' or 'S', pick_key(time)): takeoff angle in degrees (0 down, 180 up)}
# The angle used is the one of the pick chosen for the arrival (see _find_picks);
# with no valid pick (theoretical arrival) the global-model angle is kept.
# Set by Automag before each event and cleared afterwards.
_HYP_TAKEOFF = {}


def set_hyp_takeoff_angles(angles):
    """Takeoff angles (NonLinLoc RDip) for the event about to be processed."""
    _HYP_TAKEOFF.clear()
    _HYP_TAKEOFF.update(angles or {})


def clear_hyp_takeoff_angles():
    _HYP_TAKEOFF.clear()


# NonLinLoc residual (column Res) of every pick of the event being processed:
#   {(station_code, 'P' or 'S', pick_key(time)): residual [s]}
# Set by Automag before each event and cleared afterwards (empty for an events file).
_HYP_RESIDUAL = {}


def pick_key(time):
    """Key of a pick by its time, to the millisecond (the .hyp gives 1e-4 s)."""
    return f"{float(time.timestamp):.3f}"


def set_hyp_pick_residuals(residuals):
    """Pick residuals (NonLinLoc Res) for the event about to be processed."""
    _HYP_RESIDUAL.clear()
    _HYP_RESIDUAL.update(residuals or {})


def clear_hyp_pick_residuals():
    _HYP_RESIDUAL.clear()


# Stations with at least one P or S pick of weight 0 in the NonLinLoc .hyp of the event
# being processed: their traces are skipped (not used for the source parameters).
# Set by Automag before each event and cleared afterwards (empty for an events file).
_HYP_ZERO_WEIGHT = set()


def set_hyp_zero_weight_stations(stations):
    """Stations whose waveforms must not be used for the event about to be processed."""
    _HYP_ZERO_WEIGHT.clear()
    _HYP_ZERO_WEIGHT.update(stations or ())


def clear_hyp_zero_weight_stations():
    _HYP_ZERO_WEIGHT.clear()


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


def _validate_pick(trace, pick, phase, tolerance):
    """A pick of the event file is used unless:
      - its NonLinLoc residual (Res, local model of the location) is above the
        tolerance (p/s_arrival_tolerance), or
      - it is not physical: before the origin time, or an S pick at/before the P
        arrival of the trace (picked or theoretical, P is always done first).

    Upstream SourceSpec rejects any pick farther than p/s_arrival_tolerance from the
    iasp91 (or vp_tt/vs_tt) time. With local/regional picks located in a local model
    that discarded good picks (above all S) and replaced them by the global-model time.
    Note: NonLinLoc's Res already includes the station corrections (Tcorr).
    """
    res = _HYP_RESIDUAL.get((trace.stats.station, phase, pick_key(pick.time)))
    if res is not None and abs(res) > tolerance:
        logger.warning(
            f'{trace.id}: {phase} pick with NonLinLoc residual {res:.2f} s '
            f'(|Res| > {tolerance:.1f} s): ignored')
        return False
    origin_time = trace.stats.event.hypocenter.origin_time
    if origin_time is not None and pick.time <= origin_time:
        logger.warning(f'{trace.id}: {phase} pick before the origin time: ignored')
        return False
    if phase == 'S' and 'P' in trace.stats.arrivals:
        p_time = trace.stats.arrivals['P'][1]
        if pick.time <= p_time:
            logger.warning(
                f'{trace.id}: S pick {pick.time - p_time:.1f} s before the P arrival '
                f'({trace.stats.arrivals["P"][0]}): ignored')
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
    """Pick time of `phase` for this trace, or None if the event file has no valid pick.

    Several picks of the same phase (e.g. P read on HHZ and on HHN, copied to the three
    components) -> the one closest to the theoretical time, or the earliest one.
    The tolerance only produces a warning: the pick is used anyway.
    """
    picks = [p for p in trace.stats.picks
             if (p.phase or '').upper() == phase and _validate_pick(trace, p, phase, tolerance)]
    if not picks:
        return None
    if theo_pick_time is not None:
        pick = min(picks, key=lambda p: abs(p.time - theo_pick_time))
        delta_t = pick.time - theo_pick_time
        has_res = (trace.stats.station, phase, pick_key(pick.time)) in _HYP_RESIDUAL
        if abs(delta_t) > tolerance and not has_res:
            # no NonLinLoc residual to judge it (e.g. QuakeML without arrivals): only warn
            logger.warning(
                f'{trace.id}: {phase} pick - theoretical time = {delta_t:.1f} s '
                f'(above {tolerance:.1f} s): pick used anyway')
    else:
        pick = min(picks, key=lambda p: p.time)
    trace.stats.arrivals[phase] = (phase, pick.time)
    return pick.time


def add_arrival_to_trace(trace, phase, config):
    """
    Add arrival time, travel time and takeoff angle to trace for the
    given phase.

    Uses the pick of the event file whenever there is one (see _validate_pick);
    the theoretical arrival time only if there is no valid pick.
    """
    if trace.stats.station in _HYP_ZERO_WEIGHT:
        # process_traces catches it and skips this trace id
        raise ValueError(
            f'{trace.id}: pick with weight 0 in the NonLinLoc .hyp: '
            'station not used')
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
    pick_time = _find_picks(trace, phase, theo_pick_time, tolerance)
    if pick_time is not None:
        logger.info(f'{trace.id}: found {phase} pick')
        travel_time = \
            _travel_time_from_pick(trace, pick_time) or travel_time
        pick_phase = phase
        # NonLinLoc RDip of the very pick that sets the arrival
        hyp_angle = _HYP_TAKEOFF.get(
            (trace.stats.station, phase, pick_key(pick_time)))
        if hyp_angle is not None:
            takeoff_angle = float(hyp_angle)
            takeoff_method = 'NonLinLoc hyp (RDip)'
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

