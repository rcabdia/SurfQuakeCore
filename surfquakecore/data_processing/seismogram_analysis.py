from obspy import Stream, Trace, UTCDateTime, Inventory
import numpy as np
from surfquakecore.arrayanalysis.beamrun import TraceBeamResult
from surfquakecore.coincidence_trigger.cf_kurtosis import CFKurtosis
from surfquakecore.data_processing.processing_methods import spectral_derivative, spectral_integration, filter_trace, \
    add_frequency_domain_noise, normalize, wavelet_denoise, safe_downsample, smoothing, \
    trace_envelope, trim_trace, compute_entropy_trace, compute_snr, downsample_trace, particle_motion, \
    rename_trace, whiten_new_band_freq_single, run_chop_data, reverse, flip, wiener, wiener_smoothing, deconvolve, \
    add_seismic_noise, apply_cross_correlation, resolve_reference_index, remove_q
from surfquakecore.data_processing.wavelet import robust_zscore
from surfquakecore.spectral.ceprun import TraceCepstrogramResult, TraceCepstrumResult

try:
    from surfquakecore.cython_module.hampel import hampel
except:
    print("Hampel no compiled. Install gcc compiler and reinstall surfquake")

from obspy.signal.util import stack
from surfquakecore.data_processing.seismicUtils import SeismicUtils
from surfquakecore.spectral.cwtrun import TraceCWTResult
from surfquakecore.spectral.specrun import TraceSpectrumResult, TraceSpectrogramResult, TraceCrossSpectralResult
from typing import Optional
from datetime import datetime

class SeismogramData:

    @staticmethod
    def run_analysis(tr_input, config, inventory=None, fill_gaps=False):

        """
        Process a trace or 1-trace stream using a config dict.

        Parameters
        ----------
        tr_input : obspy.Trace or obspy.Stream
            The input trace or single-trace stream.
        config : list of dict
            List of processing steps, e.g. from YAML.
        inventory : obspy.Inventory, optional
            For response removal.
        fill_gaps : bool
            Whether to merge gaps using interpolation.

        Returns
        -------
        obspy.Trace
        Processed trace.
        """

        try:
            # --- Ensure input is a valid Stream or Trace ---
            if isinstance(tr_input, Trace):
                st = Stream([tr_input])
            elif isinstance(tr_input, Stream):
                st = tr_input.copy()
            else:
                print("[WARNING] Invalid trace input type, skipping.")
                return None

            # --- Handle gaps and merging ---
            if fill_gaps:
                try:
                    gaps = st.get_gaps()
                    if gaps:
                        print("[INFO] Gaps found, merging trace with interpolation...")
                        st.merge(method=1, fill_value='interpolate')
                    else:
                        st.merge(method=1)
                except Exception as e:
                    print(f"[WARNING] Failed to check/merge gaps: {e}")
                    return None
            else:
                st.merge(method=1)

            if len(st) == 0:
                print("[WARNING] Stream is empty after merging, skipping.")
                return None

            tr = st[0]

            for i in range(len(config)):
                _config = config[i]
                _keys = config[i]

                if _config['name'] == 'rmean':
                    if _config['method'] in ['linear', 'simple', 'constant', 'demean']:
                        tr.detrend(type=_config['method'])
                    elif _config['method'] == 'polynomial':
                        tr.detrend(type=_config['method'], order=_config['order'])
                    elif _config['method'] == 'spline':
                        tr.detrend(type=_config['method'], order=_config['order'], dspline=_config['dspline'])

                if _config['name'] == 'taper':
                    tr.taper(max_percentage=_config['max_percentage'], type=_config['method'],
                             max_length=_config['max_length'], side=_config['side'])

                if _config['name'] == 'normalize':
                    if _config.get('global_max', False):
                        pass  # needs all traces -> applied on the whole stream in StreamProcessing
                    elif _config['norm'] is True:
                        tr.normalize()  # divide by this trace's abs max
                    elif _config['norm'] not in (False, None):
                        tr.normalize(norm=_config['norm'])  # divide by the given value

                if _config['name'] == 'differentiate':
                    if _config['method'] == "spectral":
                        tr = spectral_derivative(tr)
                    else:
                        tr.differentiate(method=_config['method'])

                if _config['name'] == 'integrate':
                    if _config['method'] == "spectral":
                        tr = spectral_integration(tr)
                    else:
                        tr.integrate(method=_config['method'])

                if _config['name'] == 'filter':
                    tr = filter_trace(tr, _config['type'], _config['fmin'], _config['fmax'],
                                      zerophase=_config['zerophase'], corners=_config['corners'])

                if _config['name'] == 'wiener_smoothing':
                    tr = wiener_smoothing(tr, time_window=_config['time_window'],
                                          noise_power=_config['noise_power'])

                if _config['name'] == 'remove_response':
                    if _config['units'] != "Wood Anderson":
                        try:
                            tr.remove_response(inventory=inventory, pre_filt=_config['pre_filt'],
                                               output=_config['units'], water_level=_config['water_level'])
                        except:
                            print("Coudn't Remove Instrument Response, Review Inventory ", tr.id)
                            tr.data = np.array([])

                    elif _config['units'] == "Wood Anderson":
                        # print("Simulating Wood Anderson Seismograph")
                        if inventory is not None:
                            resp = inventory.get_response(tr.id, tr.stats.starttime)

                            resp = resp.response_stages[0]
                            paz_wa = {'sensitivity': 2800, 'zeros': [0j], 'gain': 1,
                                      'poles': [-6.2832 - 4.7124j, -6.2832 + 4.7124j]}

                            paz_mine = {'sensitivity': resp.stage_gain * resp.normalization_factor, 'zeros': resp.zeros,
                                        'gain': resp.stage_gain, 'poles': resp.poles}

                            try:
                                tr.simulate(paz_remove=paz_mine, paz_simulate=paz_wa,
                                            water_level=_config['water_level'])
                            except:
                                print("Coudn't deconvolve", tr.stats)
                                tr.data = np.array([])

                if _config['name'] == 'add_noise':
                    tr = add_frequency_domain_noise(tr, noise_type=_config['noise_type'], SNR_dB=_config['SNR_dB'])

                if _config['name'] == 'add_seismic_noise':
                    try:
                        tr = add_seismic_noise(tr, inventory, noise_level=_config['noise_level'],
                                               units=_config['units'], seed=_config['seed'])
                    except ValueError as e:
                        print(f"[WARNING] add_seismic_noise skipped for {tr.id}: {e}")

                if _config['name'] == 'whitening':
                    # tr = whiten(tr, _config['freq_width'], taper_edge=_config['taper_edge'])
                    # tr = whiten_new(tr, _config['freq_width'], taper_edge=_config['taper_edge'])
                    tr = whiten_new_band_freq_single(tr, fmin=_config['fmin'], fmax=_config['fmax'],
                                                     freq_width=_config['freq_width'], taper=_config['taper_edge'],
                                                     outside_scale=1e-3, eps=1e-12)

                if _config['name'] == 'remove_spikes':
                    filtered, outliers, medians, mads, thresholds = (
                        hampel(tr.data, _config['window_size'] * tr.stats.sampling_rate, _config['sigma']))
                    tr.data = filtered

                if _config['name'] == 'time_normalization':
                    if 'norm_win' in _config.keys():
                        tr = normalize(tr, norm_win=_config['norm_win'], norm_method=_config['method'])
                    else:
                        tr = normalize(tr, norm_method=_config['method'])

                if _config['name'] == 'wavelet_denoise':
                    tr = wavelet_denoise(tr, dwt=_config['dwt'], threshold=_config['threshold'])

                if _config['name'] == 'resample':
                    if tr.stats.sampling_rate < _config['sampling_rate']:
                        tr.resample(sampling_rate=_config['sampling_rate'], window='hanning',
                                    no_filter=_config['pre_filter'])
                    elif tr.stats.sampling_rate > _config['sampling_rate']:
                        tr = safe_downsample(tr, _config['sampling_rate'], pre_filter=_config['pre_filter'])
                    else:
                        pass

                if _config['name'] == 'fill_gaps':
                    st = Stream(tr)
                    st.merge(fill_value=_config['method'])
                    tr = st[0]

                if _config['name'] == 'smoothing':
                    tr = smoothing(tr, type=_config['method'], k=_config['time_window'], fwhm=_config['FWHM'])

                if _config['name'] == 'cut':
                    if 'pad' in _config.keys():
                        pass
                    else:
                        _config['pad'] = False

                    if "fill_value" in _config.keys():
                        pass
                    else:
                        _config["fill_value"] = None

                    tr = trim_trace(tr, _config)

                if _config['name'] == 'spectrum':
                    spec = TraceSpectrumResult(tr)
                    spec.compute_spectrum(method=_config['method'],
                                          order=_config.get('order', 20),
                                          nsig=_config.get('nsig'),
                                          scaling=_config.get('scaling', 'fourier'))
                    spec.to_pickle(folder_path=_config['output_path'])

                if _config['name'] == 'spectrogram':

                    if "overlap" in _config.keys():
                        overlap = _config["overlap"]
                    else:
                        overlap = 50

                    if "method" in _config.keys():
                        method = _config["method"]
                    else:
                        method = "multitaper"

                    if "nw" in _config.keys():
                        nw = _config["nw"]
                    else:
                        nw = None

                    spec = TraceSpectrogramResult(tr)
                    spec.compute_spectrogram(win=_config["win"], overlap_percent=overlap, method=method, nw=nw)
                    spec.to_pickle(folder_path=_config['output_path'])

                if _config['name'] == 'cwt':
                    cwt = TraceCWTResult(tr)

                    if "fmin" in _config.keys():
                        fmin = _config["fmin"]
                    else:
                        fmin = None

                    if "fmax" in _config.keys():
                        fmax = _config["fmax"]
                    else:
                        fmax = None

                    if "voices_per_octave" in _config.keys():
                        voices_per_octave = _config["voices_per_octave"]
                    else:
                        voices_per_octave = 16

                    cwt.compute_cwt(wavelet_type=_config['wavelet'], param=_config["param"], fmin=fmin, fmax=fmax,
                                    voices_per_octave=voices_per_octave)

                    cwt.to_pickle(folder_path=_config['output_path'])

                if _config['name'] == 'cepstrogram':

                    # The validator and the template use 'overlap_percent'; 'overlap' is kept
                    # for backward compatibility.
                    overlap = _config.get("overlap_percent", _config.get("overlap", 50))

                    if "kind" in _config.keys():
                        kind = _config["kind"]
                    else:
                        kind = "real"

                    if "qmin" in _config.keys():
                        qmin = _config["qmin"]
                    else:
                        qmin = 0

                    if "qmax" in _config.keys():
                        qmax = _config["qmax"]
                    else:
                        qmax = None

                    spec = TraceCepstrogramResult(tr)

                    spec.compute_cepstrogram(win=_config["win"], overlap_percent=overlap, kind=kind,
                                             qmin=qmin, qmax=qmax)

                    spec.to_pickle(folder_path=_config['output_path'])

                if _config['name'] == 'cepstrum':

                    if "kind" in _config.keys():
                        kind = _config["kind"]
                    else:
                        kind = "real"

                    spec = TraceCepstrumResult(tr)

                    spec.compute_cepstrum(kind=kind)

                    spec.to_pickle(folder_path=_config['output_path'])

                if _config['name'] == 'raw':
                    tr = downsample_trace(tr, factor=_config['factor'], to_int=_config['integers'], scale_target=1000)

                if _config['name'] == 'rename':
                    tr = rename_trace(tr, _config)

                if _config['name'] == 'reverse':
                    tr = reverse(tr)

                if _config['name'] == 'flip':
                    tr = flip(tr)

                if _config['name'] == 'wiener_filter':
                    # SAC WIENER prediction-error filter. Window: seconds from the trace
                    # start, or absolute times (YAML dates arrive as datetime -> UTCDateTime).
                    # .get (not .pop): the same config is reused for every trace.
                    window = tuple(UTCDateTime(t) if isinstance(t, datetime) else t
                                   for t in (_config['window_start'], _config['window_end']))
                    tr = wiener(tr, window=window,
                                ncoeff=_config.get("ncoeff", 30),
                                mu=_config.get("mu", "off"),
                                epsilon=_config.get("epsilon", "off"),
                                update=_config.get("update", "sac"))
                    tr.stats.pop("wiener", None)  # design info, not needed in the header

                if _config['name'] == 'rq':
                    tr = remove_q(tr, q=_config['q'], r=_config['r'], c=_config['c'],
                                  eta=_config['eta'], fref=_config['fref'],
                                  fmax=_config['fmax'], max_gain=_config['max_gain'])
                    tr.stats.pop("remove_q", None)

            return tr

        except Exception as e:
            print(f"[ERROR] Trace processing failed: {e}")
            return None


class StreamProcessing:
    """
    Class for applying stream-wide processing steps (e.g., stack, cross-correlation, rotate, shift).
    """

    STREAM_METHODS = {"stack", "cross_correlate", "convolve", "rotate", "shift", "synch", "concat", "beam",
                      "particle_motion",
                      "kurtosis", "cut_stream", "algebra", "chop", "deconv", "cross_spectrum", "cwt_cf", "snr",
                      "entropy", "envelope", "normalize", "dop_filter"}

    # Steps whose output is a characteristic function (the seismogram is replaced)
    CF_METHODS = {"kurtosis", "cwt_cf", "snr", "entropy", "envelope"}

    def __init__(self, stream: Stream, config: list, inventory: Optional[Inventory] = None, **kwargs):
        self.stream = stream
        self.config = config
        self.inventory = inventory
        self.kwargs = kwargs
        # keep_background=True: copy of the stream just before the first CF step,
        # so the plot can show seismogram and CF together (plotting cf_mode: both)
        self.background = None

    def run_stream_processing(self) -> Stream:
        """
        Apply each stream-wide processing method defined in config.
        """

        if self.config is None:

            return self.stream

        else:

            for step in self.config:
                method_name = step.get("name")

                if method_name not in self.STREAM_METHODS:
                    continue  # skip unknown or trace-level methods

                if (method_name in self.CF_METHODS and self.background is None
                        and self.kwargs.get("keep_background", False)):
                    self.background = self.stream.copy()  # seismograms before the first CF

                if method_name == "stack":
                    self.stream = self.apply_stack(step)
                elif method_name == "cross_correlate":
                    self.stream = self.apply_cross_correlation(step)
                elif method_name == "cross_spectrum":
                    self.stream = self.apply_cross_spectrum(step)
                elif method_name == "convolve":
                    self.stream = self.apply_cross_correlation(step, conv=True)
                elif method_name == "rotate":
                    self.stream = self.apply_rotation(step)
                elif method_name == "shift":
                    self.stream = self.apply_shift(step)
                elif method_name == "synch":
                    self.stream = self.apply_synch(step)
                elif method_name == "concat":
                    self.stream = self.apply_concat()
                elif method_name == "beam":
                    self.apply_beam(step)
                elif method_name == "particle_motion":
                    self.apply_pm(step)
                elif method_name == "kurtosis":
                    self.apply_kurtosis(step)
                elif method_name == "cwt_cf":
                    self.apply_cwt_cf(step)
                elif method_name == "cut_stream":
                    self.apply_cut(step)
                elif method_name == "algebra":
                    self.apply_algebra(step)
                elif method_name == "chop":
                    self.apply_chop(step)
                elif method_name == "deconv":
                    self.apply_deconv(step)
                elif method_name == "snr":
                    self.apply_snr(step)
                elif method_name == "entropy":
                    self.apply_entropy(step)
                elif method_name == "envelope":
                    self.apply_envelope(step)
                elif method_name == "dop_filter":
                    self.stream = self.apply_dop_filter(step)
                elif method_name == "normalize":
                    # only the global case is a stream step; per-trace normalize runs in run_analysis
                    if step.get("global_max", False):
                        self.stream.normalize(global_max=True)

            return self.stream

    def apply_deconv(self, step_config):
        """
        Cross-correlate all traces in the stream with respect to a reference trace.

        Parameters:
            step_config (dict):
                - "normalize": normalization type (default: 'full')
                - "mode": correlation mode ('full', 'valid', 'same')
                - "reference": index of the reference trace (default: 0)
                - "strict": if True, all traces must align in time (default: True)
                - "conv": if True, Performs convolution instead of correlation
        Returns:
            Stream: New stream with correlation functions as Trace objects.
        """

        # index (int) or trace id "NET.STA.LOC.CHA" (str); resolved inside deconvolve()
        reference_idx = step_config.get("reference_idx", step_config.get("reference", 0))
        normalize_method = step_config.get("normalize", True)
        strict = step_config.get("trim", False)

        if "water_level" in step_config.keys():
            water_level = step_config["water_level"]
        else:
            water_level = 0.001

        if "gaussian_filter" in step_config.keys():
            gaussian_filter = step_config["gaussian_filter"]
        else:
            gaussian_filter = None

        self.stream = deconvolve(self.stream, reference=reference_idx, water_level=water_level,
                                 tshift=0.0, normalize=normalize_method, trim=strict, taper_pct=0.05,
                                 gaussian_filter=gaussian_filter)

        return self.stream

        # Quantities that can be written into Trace.data by apply_cross_spectrum

    CROSS_SPECTRUM_OUTPUTS = {"amplitude", "phase", "real", "imag", "coherence",
                              "transfer_amplitude", "transfer_phase"}

    def apply_cross_spectrum(self, step_config):

        """
        Cross-spectral analysis of every trace of the stream with respect to a reference trace.
        Same logic as apply_cross_correlation / apply_deconv: n traces in -> n traces out
        (the reference trace is included and gives its own auto-spectrum).

        The output traces live in the FREQUENCY domain: Trace.data is sampled in frequency,
        with stats.delta = df (Hz) and stats.freq_min = first frequency (Hz). Frequency axis:
        f = stats.freq_min + np.arange(npts) * stats.delta

        Parameters:
            step_config (dict):
                - "reference" (or "reference_idx"): the reference trace, as its index (int)
                  or its trace id "NET.STA.LOC.CHA" (str) (default: 0)
                - "output": quantity stored in Trace.data (default: "amplitude")
                      "amplitude"           |Gxy|  (cross-spectral density magnitude)
                      "phase"               angle(Gxy) in degrees
                      "real" / "imag"       Re(Gxy) / Im(Gxy)
                      "coherence"           magnitude-squared coherence, 0..1
                      "transfer_amplitude"  |Gxy / Gxx|  (reference -> trace)
                      "transfer_phase"      angle(Gxy / Gxx) in degrees
                - "method": "welch" (default) or "multitaper"
                - "win": window length in seconds (welch only; None -> N/8 samples)
                - "overlap_percent": window overlap in % (default: 50.0)
                - "nw": time-bandwidth product (multitaper, default: 4.0)
                - "linf", "lsup": frequency band limits in Hz (default: 0.0, None)
                - "trim": trim all traces to their common time window (default: True)

        Convention: Gxy = E[conj(X) * Y], X = reference, Y = trace.
        The complex Gxy and the coherence are always kept in stats.csd and stats.coherence,
        whatever "output" is, so nothing is lost.

        Returns:
            Stream: new stream with one cross-spectrum trace per input trace.
        """

        reference_idx = step_config.get("reference", step_config.get("reference_idx", 0))
        output = step_config.get("output", "amplitude")
        trim = step_config.get("trim", True)

        if output not in self.CROSS_SPECTRUM_OUTPUTS:
            raise ValueError(f"Unknown cross_spectrum output '{output}'. "
                             f"Valid options: {sorted(self.CROSS_SPECTRUM_OUTPUTS)}")

        if len(self.stream) < 2:
            print("[WARNING] Need at least two traces for cross-spectrum")
            return self.stream

        # index (int) or trace id (str) -> index; raises a clear error if invalid
        reference_idx = resolve_reference_index(self.stream, reference_idx)

        kwargs = {"method": step_config.get("method", "welch"),
                  "win": step_config.get("win"),
                  "overlap_percent": step_config.get("overlap_percent", 50.0),
                  "nw": step_config.get("nw", 4.0),
                  "linf": step_config.get("linf", 0.0),
                  "lsup": step_config.get("lsup", None),
                  "output_path": step_config.get("output_path", "./")}

        results = TraceCrossSpectralResult.from_stream(self.stream, reference=reference_idx,
                                                       include_reference=True, trim=trim,
                                                       overlap_percent=kwargs["overlap_percent"],
                                                       win=kwargs["win"],
                                                       method=kwargs["method"],
                                                       nw=kwargs["nw"],
                                                       linf=kwargs["linf"],
                                                       lsup=kwargs["lsup"])

        output_dir = step_config.get("output_path")
        if output_dir:
            for res in results:
                res.to_pickle(output_dir, compress=step_config.get("compress", True))

        return self.stream

    def apply_chop(self, step_config):

        """
        Chop continuous seismic data into a chunks of specific length,
        clock-aligned MiniSEED files.
        """

        max_interpolation_gap = step_config.pop('max_interpolation_gap', 2)
        run_chop_data(self.stream, chunk_length=step_config["chunk_length"], min_length=step_config["min_length"],
                      max_interpolation_gap=max_interpolation_gap, output_dir=step_config["output_dir"],
                      overlap=step_config["overlap"])

    def apply_algebra(self, step_config):
        """
        Apply algebraic expression to the stream traces
        result = ta.evaluate("exp(tr1) + sin(tr2) * sqrt(abs(tr3))")
        result = ta.evaluate("tr1 + tr2, tr1 - tr2")
        """

        from surfquakecore.algebra.trace_algebra import TraceAlgebra
        ta = TraceAlgebra(self.stream, output_label="ALG", trim=step_config.get("trim"),
                          fill_gaps=step_config.get("fill_gaps"), resample=True)

        self.stream = ta.evaluate(step_config["expression"])

        return self.stream

    def apply_cut(self, step_config):

        from obspy import UTCDateTime

        """
        Cut traces based on a phase, reference, or absolute UTC start/end.

        Usage:
            cut phase <phase_name> <t_before> <t_after>
            cut reference <t_before> <t_after>
            cut absolute <start: "YYYY-MM-DD HH:MM:SS"> <end: "YYYY-MM-DD HH:MM:SS">
        """

        new_traces = []

        method = step_config.get("method")

        # Case 1: Absolute time cut
        if method == "absolute":
            try:
                start_str = step_config["start"]
                end_str = step_config["end"]
                t1 = UTCDateTime(start_str)
                t2 = UTCDateTime(end_str)
            except Exception as e:
                print(f"[ERROR] Invalid date format: {e}")
                return

            for tr in self.stream:
                try:
                    tr.trim(starttime=t1, endtime=t2, pad=True, fill_value=0)
                except Exception as e:
                    print(f"[ERROR] Could not cut {tr.id}: {e}")

        # Case 2: Cut around a phase pick
        elif method == "phase":
            try:
                phase_name = step_config["phase_name"]
                t_before = float(step_config["t_before"])
                t_after = float(step_config["t_after"])
            except (IndexError, ValueError):
                print("[ERROR] Usage: cut --phase <name> <t_before> <t_after>")
                return

            for tr in self.stream:
                phase_time = None

                if hasattr(tr.stats, "picks"):
                    matching_picks = [
                        pick for pick in tr.stats.picks
                        if pick.get("phase", "").lower() == phase_name.lower()
                    ]
                    if matching_picks:
                        # Take the last one
                        phase_time = UTCDateTime(float(matching_picks[-1]["time"]))

                if phase_time is None:
                    print(f"[WARN] Trace {tr.id} missing phase '{phase_name}' — skipped.")
                    continue

                try:
                    phase_time = UTCDateTime(phase_time)
                    t1 = phase_time - t_before
                    t2 = phase_time + t_after
                    tr.trim(starttime=t1, endtime=t2, pad=True, fill_value=0)
                except Exception as e:
                    print(f"[ERROR] Could not cut {tr.id}: {e}")


        # Case 3: Reference-based cut
        elif method == "reference":
            try:
                t_before = float(step_config["t_before"])
                t_after = float(step_config["t_after"])
            except (IndexError, ValueError):
                print("[ERROR] Usage: cut --reference <t_before> <t_after>")
                return

            # get reference times
            ref_time = None
            for tr in self.stream:
                if hasattr(tr.stats, "references"):
                    ref_time = tr.stats.references[-1]
                    if isinstance(ref_time, (float, int)):
                        ref_time = UTCDateTime(ref_time)

            if not ref_time:
                print("[ERROR] No reference time found. Cannot cut.")
                return

            try:
                t1 = ref_time - t_before
                t2 = ref_time + t_after
            except Exception as e:
                print(f"[ERROR] Invalid reference time: {e}")
                return

            for tr in self.stream:
                try:
                    tr.trim(starttime=t1, endtime=t2, pad=True, fill_value=0)
                except Exception as e:
                    print(f"[ERROR] Could not cut {tr.id}: {e}")

        return self.stream

    def apply_stack(self, step_config):

        if len(self.stream) == 0:
            return self.stream  # Return empty

        method = "linear"
        if step_config["method"] == "pw" or step_config["method"] == "root":
            method = (step_config["method"], step_config["order"])
        elif step_config["method"] == "linear":
            method = step_config["method"]
        # Ensure all traces are the same length
        min_length = min(len(tr.data) for tr in self.stream)
        trimmed_data = np.array([tr.data[:min_length] for tr in self.stream])

        # Apply the stack
        stacked_array = stack(trimmed_data, stack_type=method)

        # Create a new Trace with metadata from the first one
        stacked_trace = Trace(data=stacked_array)
        stacked_trace.stats = self.stream[0].stats.copy()
        stacked_trace.stats.station = "STA"
        stacked_trace.stats.network = "NET"
        stacked_trace.stats.channel = "STK"  # Mark it's a stacked trace

        # Return a new Stream
        return Stream(traces=[stacked_trace])

    def apply_cross_correlation(self, step_config, conv=False):
        """
        Cross-correlate (or convolve) all traces in the stream with respect to a reference trace.
        The work is done by processing_methods.apply_cross_correlation.

        Parameters:
            step_config (dict):
                - "normalize": normalization type (default: 'full')
                - "mode": correlation mode ('full', 'valid', 'same')
                - "reference_idx" (or "reference"): the reference (master) trace, given as its
                  index in the stream (int) or its trace id "NET.STA.LOC.CHA" (str) (default: 0)
                - "trim": if True, all traces are trimmed to the common time window (default: False)
            conv: if True, performs convolution instead of correlation
        Returns:
            Stream: New stream with correlation functions as Trace objects.
        """
        reference = step_config.get("reference_idx", step_config.get("reference", 0))

        return apply_cross_correlation(self.stream,
                                       reference=reference,
                                       mode=step_config.get("mode", 'full'),
                                       normalize=step_config.get("normalize", 'full'),
                                       trim=step_config.get("trim", False),
                                       conv=conv)

    # Rotations that start from Z/N/E: with an inventory, the sensors are first oriented to
    # true Z/N/E using the azimuth/dip of each channel (OBS 1/2, misoriented sensors)
    ROTATIONS_FROM_ZNE = ("->ZNE", "NE->RT", "ZNE->LQT")

    def apply_rotation(self, step_config):
        """
        Rotate the components of each station.

        step_config keys:
            - "type": '->ZNE', 'NE->RT', 'RT->NE', 'ZNE->LQT', 'LQT->ZNE'
            - "method": 'GAC' (angles from the header) or 'FREE' (not needed for '->ZNE')
            - "angle", "inclination": back-azimuth / inclination in degrees (FREE)
            - "use_inventory": orient the sensors with the inventory azimuth/dip before
              rotating (default True; only used when an inventory is given)
        """
        rot_type = step_config["type"]
        use_inventory = step_config.get("use_inventory", True)

        # 1. Orientation from the metadata: 1/2, Y/X... -> true Z/N/E
        if rot_type in self.ROTATIONS_FROM_ZNE and use_inventory and self.inventory is not None:
            self.stream, n_rot, n_skip = SeismicUtils.rotate_to_zne_with_inventory(
                self.stream, self.inventory)
            print(f"[INFO] Orientation from inventory: {n_rot} station groups rotated to ZNE, "
                  f"{n_skip} not rotated")
        elif rot_type == "->ZNE":
            print("[ERROR] Rotation '->ZNE' needs the metadata (inventory) with the azimuth "
                  "and dip of each channel. Stream unchanged.")
            return self.stream

        if rot_type == "->ZNE":
            return self.stream

        # 2. Standardise the codes (1/2, Y/X not oriented above are renamed to N/E) and
        #    trim each station to its common time window
        self.stream = SeismicUtils.standardize_to_NE_components(self.stream, auto_trim=True)

        if "GAC" in step_config["method"]:
            # angles per station from the header (geodetic first, stats.back_azimuth as fallback)
            back_azimuth = inclination = None
        else:
            back_azimuth = step_config["angle"]
            inclination = step_config.get("inclination", 0.0)

        # 3. Rotate station by station (ObsPy renames the rotated channels itself)
        self.stream, n_rot, n_skip = SeismicUtils.rotate_per_station(
            self.stream, rot_type, back_azimuth=back_azimuth, inclination=inclination)
        print(f"[INFO] Rotation '{rot_type}': {n_rot} station groups rotated, {n_skip} not rotated")

        return self.stream

    def apply_shift(self, step_config):
        """
        Apply time alignment to traces in the stream using manual time shifts,
        pick-based phase alignment, or theoretical arrival time alignment.

        Supported shift strategies (evaluated in priority order):

        1. Theoretical Phase Alignment (`phase_theo`)
            Aligns to the theoretical arrival time stored in
            `trace.stats.geodetic['arrivals']`.

        2. Pick-Based Phase Alignment (`phase`)
            Aligns to the observed pick time in `trace.stats.picks`.

        3. Manual Time Shifts (`time_shifts`)
            Adds a fixed offset (in seconds) to the starttime of each trace.

        Parameters
        ----------
        step_config : dict
            Keys:
                - "phase_theo": str, optional
                    Phase name to align using theoretical arrival.
                - "phase": str, optional
                    Phase name to align using pick.
                - "time_shifts": list of float, optional
                    Per-trace time offsets to apply.

        Returns
        -------
        stream : obspy.Stream
            Stream with aligned traces.

        Notes
        -----
        - If both "phase" and "time_shifts" are provided, phase alignment takes precedence.
        - If no valid shift config is given, stream is returned unchanged.
        - If alignment exceeds data length, trace is skipped.
        """
        try:
            phase_theo = step_config.get("phase_theo")
            phase_pick = step_config.get("phase")
            time_shifts = step_config.get("time_shifts")

            if phase_theo:
                for tr in self.stream:
                    arrivals = tr.stats.get("geodetic", {}).get("arrivals", [])
                    theo_time = None
                    for arr in arrivals:
                        if arr.get("phase") == phase_theo:
                            theo_time = arr.get("time")
                            break
                    if theo_time is not None:
                        shift_amount = UTCDateTime(theo_time) - tr.stats.starttime
                        tr.stats.starttime = UTCDateTime(0)
                        tr.data = tr.data[int(shift_amount / tr.stats.delta):]
                    else:
                        print(f"[WARN] Trace {tr.id} missing theoretical phase '{phase_theo}' — skipped.")

            elif phase_pick:
                for tr in self.stream:
                    picks = getattr(tr.stats, "picks", [])
                    pick_time = None
                    for pick in picks:
                        if pick.get("phase") == phase_pick:
                            pick_time = pick.get("time")
                            break
                    if pick_time is not None:
                        shift_amount = UTCDateTime(pick_time) - tr.stats.starttime
                        tr.stats.starttime = UTCDateTime(0)
                        tr.data = tr.data[int(shift_amount / tr.stats.delta):]
                    else:
                        print(f"[WARN] Trace {tr.id} missing picked phase '{phase_pick}' — skipped.")

            elif time_shifts:
                for i, shift_val in enumerate(time_shifts):
                    if i < len(self.stream):
                        self.stream[i].stats.starttime += shift_val

            else:
                print("[WARN] No valid shift config found (phase, phase_theo, or time_shifts). No action taken.")

        except Exception as e:
            print(f"[ERROR] apply_shift failed: {e}")

        return self.stream

    def apply_synch(self, step_config):

        if step_config["method"] == "starttime":
            ref_starttime = UTCDateTime("1983-12-23T00:00:00.0")
            for i, tr in enumerate(self.stream):
                self.stream[i].stats.starttime = ref_starttime

        elif step_config["method"] == "MCCC":
            self.stream, _ = SeismicUtils.multichannel(self.stream, resample=False)

        return self.stream

    def apply_concat(self):
        self.stream.merge(method=1, fill_value='interpolate')
        return self.stream

    def apply_beam(self, step_config):
        bm = TraceBeamResult(stream=self.stream, overlap=step_config["overlap"], fmin=step_config["fmin"],
                             fmax=step_config["fmax"], smax=step_config["smax"], slow_grid=step_config["slow_grid"],
                             inventory=self.inventory, timewindow=step_config["timewindow"],
                             method=step_config["method"])

        bm.compute_beam()
        bm.to_pickle(folder_path=step_config["output_folder"])

    def apply_kurtosis(self, step_config):
        cf_kurt = CFKurtosis(self.stream, step_config["CF_decay_win"], 4, step_config["fmin"], step_config["fmax"])
        self.stream = cf_kurt.run_kurtosis()

    def apply_cwt_cf(self, step_config):
        from surfquakecore.data_processing.wavelet import cwt_cf_stream, combine_cf_streams

        # cf_type: "power" (default) | "centroid" | "entropy",
        # or several, e.g. "power,entropy" or ["power", "entropy"] -> combined per station
        cf_type = step_config.get("cf_type", "power")
        if isinstance(cf_type, str):
            cf_type = [c.strip() for c in cf_type.split(",") if c.strip()]

        cfs = cwt_cf_stream(self.stream,
                            fmin=step_config["fmin"],
                            fmax=step_config["fmax"],
                            cycles=step_config["cycles"],
                            voices_per_octave=step_config["voices_per_octave"],
                            wavelet=step_config["wavelet_type"],
                            lowpass_freq=step_config.get("lowpass_freq", 0.15),
                            cf_type=tuple(cf_type),
                            win_before=step_config.get("win_before", 10.0),
                            win_after=step_config.get("win_after", 2.0),
                            direction=step_config.get("direction", "up"),
                            gap=step_config.get("gap", 0.5),
                            win_kurt=step_config.get("win_kurt", 3.0))

        if len(cf_type) == 1:
            self.stream = cfs[cf_type[0]]
            if "norm" in step_config:  # optional: single CF in sigma units
                self.stream = robust_zscore(self.stream,
                                            norm=step_config["norm"],
                                            q=step_config.get("tail_quantile", 0.99))
        else:
            self.stream = combine_cf_streams(*[cfs[c] for c in cf_type],
                                             method=step_config.get("combine", "max"),
                                             norm=step_config.get("norm", "mad"),
                                             q=step_config.get("tail_quantile", 0.99),
                                             tolerance=step_config.get("tolerance", 0.0),
                                             p=step_config.get("p", 3.0),
                                             final_norm=step_config.get("final_norm", False))

    def apply_dop_filter(self, step_config):
        """
        Degree-Of-Polarization filter of every 3-component sensor (Schimmel & Gallart, 2004).
        The S-transform of Z/N/E is weighted by DOP**power and inverted. With an inventory,
        Z/1/2 sensors are oriented to Z/N/E first (use_inventory, default True). Already
        rotated Z/R/T and L/Q/T sensors are filtered as they are. DOP window: wlen = 'auto'
        (default, wfac x cycle periods), a number of samples, or wlenf > 0 (legacy).
        """
        from surfquakecore.polarization.dop_filter import dop_filter_stream

        inventory = self.inventory if step_config.get("use_inventory", True) else None
        return dop_filter_stream(self.stream, step_config["fmin"], step_config["fmax"],
                                 inventory=inventory,
                                 nfreq=step_config.get("nfreq", 50),
                                 flog=step_config.get("flog", False),
                                 cycle=step_config.get("cycle", 3.0),
                                 wlen=step_config.get("wlen", "auto"),
                                 wfac=step_config.get("wfac", 0.5),
                                 wlenf=step_config.get("wlenf", 0.0),
                                 pw=step_config.get("pow", 4.0),
                                 nflen=step_config.get("nflen", 2),
                                 ave=step_config.get("ave", False),
                                 mode=step_config.get("mode", "elliptical"),
                                 ell=step_config.get("ell", 1.0),
                                 zdeg=step_config.get("zdeg", 15.0),
                                 wdeg=step_config.get("wdeg", 15.0),
                                 BB=step_config.get("BB", 10.0),
                                 power=step_config.get("power", 1.0),
                                 dop_min=step_config.get("dop_min", 0.0),
                                 inverse=step_config.get("inverse", "local"),
                                 taper=step_config.get("taper", 0.1),
                                 keep_others=step_config.get("keep_others", True))

    def apply_snr(self, step_config):

        snr_list = []

        for tr in self.stream:
            snr = compute_snr(tr, method=step_config['method'], sign_win=step_config['sign_win'],
                              noise_win=step_config['noise_win'])
            snr_list.append(snr)

        self.stream = Stream(snr_list)

    def apply_entropy(self, step_config):

        if "overlap" in step_config.keys():
            overlap = step_config['overlap'] * 1E-2
        else:
            overlap = 0.5

        entropy_list = []

        for tr in self.stream:
            entropy_tr = compute_entropy_trace(tr, win=step_config['win'], overlap=overlap)
            entropy_list.append(entropy_tr)

        self.stream = Stream(entropy_list)

    def apply_envelope(self, step_config):

        envelope_list = []
        env_tr = None

        for tr in self.stream:
            if step_config['name'] == 'envelope':
                if step_config['method'] == "SMOOTH" and "corner_freq" in step_config.keys():
                    env_tr = trace_envelope(tr, method=step_config['method'], corner_freq=step_config['corner_freq'])
                else:
                    env_tr = trace_envelope(tr, method=step_config['method'])

            envelope_list.append(env_tr)

        self.stream = Stream(envelope_list)

    def apply_pm(self, step_config):

        """
        Run particle motion analysis for current displayed stream.
        Usage: pm
        """

        from collections import defaultdict

        if "output_path" not in step_config.keys():
            write_output = None
        else:
            write_output = step_config["output_path"]

        common_start = max(tr.stats.starttime for tr in self.stream)
        common_end = min(tr.stats.endtime for tr in self.stream)
        self.stream.trim(starttime=common_start, endtime=common_end, pad=True, fill_value=0)

        trace_list = list(self.stream)
        if not trace_list:
            print("[WARN] No traces currently displayed.")
            return

        # Group traces by (net, sta, loc)
        grouped = defaultdict(list)
        for tr in trace_list:
            key = (tr.stats.network, tr.stats.station, tr.stats.location)
            grouped[key].append(tr)

        valid_sets = []
        accepted_combos = [
            ("Z", "N", "E"),
            ("Z", "1", "2"),
            ("Z", "Y", "X")
        ]

        for key, traces in grouped.items():
            comp_map = {tr.stats.channel[-1].upper(): tr for tr in traces}

            for names in accepted_combos:
                if all(c in comp_map for c in names):
                    # Reorder as Z, N, E regardless of naming
                    z, n, e = comp_map[names[0]].copy(), comp_map[names[1]].copy(), comp_map[names[2]].copy()
                    print(f"[INFO] Mapping channels {names} → Z, N, E for station {key[1]}")

                    try:

                        min_len = min(len(z.data), len(n.data), len(e.data))
                        z.data, n.data, e.data = z.data[:min_len], n.data[:min_len], e.data[:min_len]

                        valid_sets.append((z, n, e))
                    except Exception as err:
                        print(f"[WARN] Failed trimming for station {key[1]}: {err}")
                    break  # only process the first valid combo

        if not valid_sets:
            print("[WARN] No valid 3-component sets (ZNE, Z12, ZYX) found.")
            return

        for z, n, e in valid_sets:
            print(f"[INFO] Plotting particle motion for {z.id}")
            particle_motion(z, n, e, save_path=write_output)
