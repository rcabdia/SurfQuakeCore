from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np


PulseShape = Literal["t", "p", "o", "i", "F"]  # triangular, parabolic, Ohnaka, Dirac, file
PulseMode = Literal["STEP", "IMP"]
OutputType = Literal["D", "V", "A"]


def _next_pow2(n: int) -> int:
    n = int(n)
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p *= 2
    return p


def _central_time_vector(npts: int, dt: float) -> np.ndarray:
    # Centered time vector (useful for zero-phase pulses); symmetric about 0
    t = (np.arange(npts) - (npts // 2)) * dt
    return t.astype(float)


@dataclass(frozen=True)
class Pulse:
    """Pure-Python replica of CPS hpulse96 *pulse construction* and application.

    This avoids Fortran CLI/argv issues while keeping the same user-facing ideas:
    shape (-t/-p/-o/-i/-F), duration control (-l), Ohnaka alpha (-a),
    multiplier (-m), STEP vs IMP, and optional zero-phase (-Z).

    What this class DOES:
      - build a pulse s(t) on a time grid (STEP or IMP)
      - produce its rFFT spectrum S(f)
      - apply it to time series (convolution) or to rFFT spectra (multiplication)

    What it does NOT do (yet):
      - parse CPS binary hspec96.grn (we can add a reader later)
      - do CPS unit scaling conventions (dyne-cm etc.). Here we only do calculus.
    """

    shape: PulseShape = "t"
    L: int = 1
    alpha: float = 2.5
    mult: float = 1.0
    mode: PulseMode = "STEP"
    zero_phase: bool = False
    user_pulse: Optional[np.ndarray] = None  # if shape == "F"

    def _base_pulse_imp(self, dt: float, npts: int) -> np.ndarray:
        """Return impulse-like pulse with (approx) unit area on the grid."""
        if self.shape == "i":
            p = np.zeros(npts, dtype=float)
            p[0] = 1.0 / dt
            return p

        if self.shape == "F":
            if self.user_pulse is None:
                raise ValueError("shape='F' requires user_pulse")
            p = np.zeros(npts, dtype=float)
            u = np.asarray(self.user_pulse, dtype=float)
            m = min(len(u), npts)
            p[:m] = u[:m]
            area = float(np.sum(p) * dt)
            if area != 0.0:
                p /= area
            return p

        if self.shape in ("t", "p"):
            # -t base = 2*L*dt ; -p base = 4*L*dt
            half_width = (self.L if self.shape == "t" else 2 * self.L) * dt

            t = _central_time_vector(npts, dt) if self.zero_phase else (np.arange(npts) * dt)
            x = np.abs(t) / half_width
            p = np.zeros(npts, dtype=float)

            if self.shape == "t":
                mask = x <= 1.0
                p[mask] = 1.0 - x[mask]
            else:
                mask = x <= 1.0
                p[mask] = 1.0 - x[mask] ** 2

            area = float(np.sum(p) * dt)
            if area != 0.0:
                p /= area
            return p

        if self.shape == "o":
            # Ohnaka (causal): p(t)=alpha^2 * t * exp(-alpha*t), t>=0, unit-area continuous
            t = np.arange(npts, dtype=float) * dt
            a = float(self.alpha)
            p = (a * a) * t * np.exp(-a * t)
            area = float(np.sum(p) * dt)
            if area != 0.0:
                p /= area
            return p

        raise ValueError(f"Unknown shape: {self.shape}")

    def time_function(self, dt: float, npts: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (t, s(t)) for this pulse."""
        dt = float(dt)
        npts = int(npts)
        if npts <= 0:
            raise ValueError("npts must be > 0")

        imp = self._base_pulse_imp(dt, npts)

        if self.mode == "IMP":
            s = imp
        elif self.mode == "STEP":
            s = np.cumsum(imp) * dt
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        s = self.mult * s
        t = _central_time_vector(npts, dt) if (self.zero_phase and self.shape in ("t", "p")) else (np.arange(npts) * dt)
        return t, s

    def spectrum_rfft(self, dt: float, npts: int, nfft: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return (freq, S(f)) where S is rFFT of s(t) padded to nfft."""
        dt = float(dt)
        npts = int(npts)
        if nfft is None:
            nfft = _next_pow2(npts)
        nfft = int(nfft)

        _, s = self.time_function(dt, npts)
        x = np.zeros(nfft, dtype=float)
        m = min(npts, nfft)
        x[:m] = s[:m]

        S = np.fft.rfft(x)
        f = np.fft.rfftfreq(nfft, d=dt)
        return f, S

    def apply_to_time_series(self, traces: np.ndarray, dt: float, *, nfft: Optional[int] = None) -> np.ndarray:
        """Convolve pulse with time-domain traces using FFTs."""
        x = np.asarray(traces, dtype=float)
        dt = float(dt)

        if x.ndim == 1:
            x2 = x[None, :]
        elif x.ndim == 2:
            x2 = x
        else:
            raise ValueError("traces must be 1D or 2D")

        ntr, npts = x2.shape
        if nfft is None:
            nfft = _next_pow2(2 * npts)
        nfft = int(nfft)

        _, S = self.spectrum_rfft(dt, npts, nfft=nfft)

        out = np.empty((ntr, npts), dtype=float)
        for i in range(ntr):
            xi = np.zeros(nfft, dtype=float)
            xi[:npts] = x2[i]
            X = np.fft.rfft(xi)
            yi = np.fft.irfft(X * S, n=nfft)
            out[i] = yi[:npts]

        return out[0] if x.ndim == 1 else out

    def apply_to_rfft_greens(self, G: np.ndarray, dt: float, npts: int, *, nfft: Optional[int] = None) -> np.ndarray:
        """Multiply rFFT-domain Green's functions by the pulse spectrum and iFFT to time."""
        dt = float(dt)
        npts = int(npts)
        if nfft is None:
            nfft = _next_pow2(npts)
        nfft = int(nfft)
        nfreq = nfft // 2 + 1

        Gc = np.asarray(G, dtype=np.complex128)
        if Gc.ndim == 1:
            G2 = Gc[None, :]
        elif Gc.ndim == 2:
            G2 = Gc
        else:
            raise ValueError("G must be 1D or 2D")

        if G2.shape[1] != nfreq:
            raise ValueError(f"Expected nfreq={nfreq} for nfft={nfft}, got {G2.shape[1]}")
        _, S = self.spectrum_rfft(dt, npts, nfft=nfft)

        out = np.empty((G2.shape[0], npts), dtype=float)
        for i in range(G2.shape[0]):
            yi = np.fft.irfft(G2[i] * S, n=nfft)
            out[i] = yi[:npts]

        return out[0] if Gc.ndim == 1 else out


def convert_output(traces: np.ndarray, dt: float, output: OutputType) -> np.ndarray:
    """Convert velocity-like traces to D/V/A by simple numerical calculus."""
    x = np.asarray(traces, dtype=float)
    dt = float(dt)

    if output == "V":
        return x
    if output == "D":
        return np.cumsum(x, axis=-1) * dt
    if output == "A":
        return np.diff(x, axis=-1, prepend=x[..., :1]) / dt
    raise ValueError(f"Unknown output: {output}")
