from .beam import validate_beam
from .cepstrogram import validate_cepstrogram
from .ceptrum import validate_cepstrum
from .concat import validate_concat
from .convolve import validate_convolve
from .cross_spectrum import validate_cross_spectrum
from .cut import validate_cut
from .cut_stream import validate_cut_stream
from .cwt import validate_cwt
from .cwt_cf import validate_cwt_cf
from .deconv import validate_deconv
from .entropy import validate_entropy
from .flip import validate_flip
from .particle import validate_particle
from .raw import validate_raw
from .rename import validate_rename
from .reverse import validate_reverse
from .rmean import validate_rmean
from .snr import validate_snr
from .spectrogram import validate_spectrogram
from .spectrum import validate_spectrum
from .stack import validate_stack
from .synch import validate_synch
from .taper import validate_taper
from .normalize import validate_normalize
from .integrate import validate_integrate
from .filter import validate_filter
from .shift import validate_shift
from .remove_response import validate_remove_response
from .differentiate import validate_differentiate
from .wiener import validate_wiener
from .wiener_smoothing import validate_wiener_smoothing
from .add_noise import validate_add_white_noise
from .add_seismic_noise import validate_add_seismic_noise
from .whitening import validate_whitening
from .remove_spikes import validate_remove_spikes
from .time_normalization import validate_time_normalization
from .wavelet_denoise import validate_wavelet_denoise
from .resample import validate_resample
from .fill_gaps import validate_fill_gaps
from .smoothing import validate_smoothing
from .rotate import validate_rotate
from .cross_correlate import validate_cross_correlate
from .envelope import validate_envelope
from .kurtosis import validate_kurtosis
from .algebra import validate_algebra
from .chop_cont import validate_chop_cont
from .rq import validate_rq
from .dop_filter import validate_dop_filter

CHECK_DISPATCH = {
    'rmean': validate_rmean,
    'taper': validate_taper,
    'normalize': validate_normalize,
    'integrate': validate_integrate,
    'filter': validate_filter,
    'shift': validate_shift,
    'remove_response': validate_remove_response,
    'differentiate': validate_differentiate,
    'wiener_filter': validate_wiener,
    'add_noise': validate_add_white_noise,
    'add_seismic_noise': validate_add_seismic_noise,
    'whitening': validate_whitening,
    'remove_spikes': validate_remove_spikes,
    'time_normalization': validate_time_normalization,
    'wavelet_denoise': validate_wavelet_denoise,
    'resample': validate_resample,
    'fill_gaps': validate_fill_gaps,
    'smoothing': validate_smoothing,
    'rotate': validate_rotate,
    'cross_correlate': validate_cross_correlate,
    'stack': validate_stack,
    'synch': validate_synch,
    'envelope': validate_envelope,
    'cut': validate_cut,
    'cut_stream': validate_cut_stream,
    'spectrum': validate_spectrum,
    'spectrogram': validate_spectrogram,
    'cwt': validate_cwt,
    'entropy': validate_entropy,
    'snr': validate_snr,
    'raw': validate_raw,
    'beam': validate_beam,
    'concat': validate_concat,
    'particle_motion': validate_particle,
    'rename': validate_rename,
    'kurtosis': validate_kurtosis,
    'algebra': validate_algebra,
    'chop': validate_chop_cont,
    'reverse': validate_reverse,
    'flip': validate_flip,
    'convolve': validate_convolve,
    'wiener_smoothing': validate_wiener_smoothing,
    'deconv': validate_deconv,
    'cross_spectrum': validate_cross_spectrum,
    'cwt_cf': validate_cwt_cf,
    'cepstrogram': validate_cepstrogram,
    'cepstrum': validate_cepstrum,
    'rq': validate_rq,
    'dop_filter': validate_dop_filter}

def validate_step(step_type, config):
    if step_type not in CHECK_DISPATCH:
        raise ValueError(f"No validator implemented for step type '{step_type}'")
    return CHECK_DISPATCH[step_type](config)