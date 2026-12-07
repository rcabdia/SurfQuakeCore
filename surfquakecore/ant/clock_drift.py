#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clock_drift.py — automatic clock-drift polynomials from ANT daily stacks.

Port of the ISP clock tool (EGF frame -> cross / plot_fit) to a fully automatic
workflow for SurfQuakeCore:

    1. Read a moving-window ("daily") stack pickle written by
       clock_process.daily_stack_part:  {"dates": [...], "stream": Stream}
    2. Pre-process every window (detrend, taper, band-pass and, optionally,
       a group-velocity window on both branches).
    3. Measure the time shift of every window against a reference
       (the mean of all windows or one chosen window) with sub-sample
       precision (parabolic interpolation of the normalised CC peak).
    4. Fit the drift with polynomials of increasing degree and pick the one
       with the lowest BIC, in two passes:
           pass 1: degree scan on all points -> reject outliers on its residuals
                   (robust MAD threshold)
           pass 2: degree scan again on the inliers -> final polynomial
    5. Save the result with the same keys as ISP (plus the new ones) and a figure.

Sign convention: a positive shift means the window is *late* with respect to
the reference, i.e. the correlation of the pair (sta1_sta2) has moved towards
positive lags.  For the pair i_j that is  clock_error(j) - clock_error(i)
up to the crossstack sign convention (corr = X_i * conj(X_j)).
"""

import os
import pickle
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from numpy.polynomial import Polynomial
from scipy.signal import correlate, correlation_lags


# --------------------------------------------------------------------------- #
#  Polynomial selection by BIC with outlier rejection                         #
# --------------------------------------------------------------------------- #

@dataclass
class PolyFitResult:
    degree: int
    coeffs: np.ndarray            # ascending order: c0 + c1 x + c2 x^2 ...
    bic: dict                     # {degree: BIC} of the final pass
    bic_pass1: dict               # {degree: BIC} of the first pass
    degree_pass1: int
    inliers: np.ndarray           # boolean mask over the input points
    y_model: np.ndarray           # model evaluated at the inlier x
    resid: np.ndarray             # y - y_model at the inliers
    R2: float
    chi2_red: float
    std_err: float
    threshold: float = np.nan     # outlier threshold used in pass 1 (same units as y)

    def model(self):
        return np.poly1d(self.coeffs[::-1])

    def __call__(self, x):
        return Polynomial(self.coeffs)(np.asarray(x, dtype=float))


def _bic_scan(x, y, w, deg_min, deg_max, eps):
    """
    Weighted least-squares fit for every degree in [deg_min, deg_max] and its BIC.

        BIC = n ln(RSS_w / n) + k ln(n),  k = degree + 1

    Degrees that would leave fewer than 1 degree of freedom are skipped.
    Returns (best_degree, {deg: BIC}, {deg: Polynomial}).
    """
    n = len(x)
    bics, polys = {}, {}
    for deg in range(deg_min, deg_max + 1):
        k = deg + 1
        if n - k < 1:
            break
        # Polynomial.fit works on a scaled domain -> numerically stable for
        # x in days (hundreds) and degrees up to ~6.  w multiplies the residual.
        p = Polynomial.fit(x, y, deg, w=np.sqrt(w))
        rss = float(np.sum(w * (y - p(x)) ** 2))
        # floor RSS so a perfect fit (e.g. no drift at all) does not give -inf
        rss = max(rss, n * eps ** 2)
        bics[deg] = n * np.log(rss / n) + k * np.log(n)
        polys[deg] = p
    if not bics:
        raise ValueError(f"Not enough points ({n}) to fit a polynomial of degree {deg_min}")
    best = min(bics, key=bics.get)
    return best, bics, polys


def fit_polynomial_bic(x: Sequence[float], y: Sequence[float],
                       weights: Optional[Sequence[float]] = None,
                       deg_min: int = 1, deg_max: int = 4,
                       outlier_k: float = 3.0,
                       eps: float = 1e-6) -> PolyFitResult:
    """
    Two-pass polynomial fit with BIC degree selection.

    Pass 1: scan degrees on all points, keep the BIC-best fit and reject points
            whose residual exceeds outlier_k * 1.4826 * MAD(residuals).
    Pass 2: scan degrees again on the inliers only; the BIC-best fit is final.

    :param x: abscissa (days)
    :param y: drift (s)
    :param weights: optional weights (e.g. CC coefficient); None -> uniform
    :param deg_min, deg_max: degree range to test
    :param outlier_k: rejection threshold in robust sigmas (<= 0 disables rejection)
    :param eps: resolution floor (s) for the RSS, avoids log(0) for perfect fits
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(x) if weights is None else np.clip(np.asarray(weights, dtype=float), 1e-6, None)

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    if deg_min < 0 or deg_max < deg_min:
        raise ValueError("Need 0 <= deg_min <= deg_max")

    # ---- pass 1: all (finite) points
    xi, yi, wi = x[ok], y[ok], w[ok]
    deg1, bic1, polys1 = _bic_scan(xi, yi, wi, deg_min, deg_max, eps)
    r1 = yi - polys1[deg1](xi)

    inliers = ok.copy()
    threshold = np.nan
    if outlier_k and outlier_k > 0:
        mad = np.median(np.abs(r1 - np.median(r1)))
        sigma = 1.4826 * mad
        # do not reject anything below the measurement resolution
        threshold = outlier_k * max(sigma, eps)
        keep = np.abs(r1 - np.median(r1)) <= threshold
        inliers[np.where(ok)[0][~keep]] = False

    # ---- pass 2: inliers only
    xf, yf, wf = x[inliers], y[inliers], w[inliers]
    deg2, bic2, polys2 = _bic_scan(xf, yf, wf, deg_min, deg_max, eps)
    p = polys2[deg2]
    coeffs = p.convert().coef  # back to the unscaled domain, ascending order
    coeffs = np.pad(coeffs, (0, deg2 + 1 - len(coeffs)))  # convert() trims zero tails

    y_model = p(xf)
    resid = yf - y_model
    n, k = len(xf), deg2 + 1
    dof = max(n - k, 1)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yf - yf.mean()) ** 2))
    if ss_tot > 0:
        R2 = 1.0 - ss_res / ss_tot
    else:
        R2 = 1.0 if ss_res <= n * eps ** 2 else np.nan
    std_err = np.sqrt(ss_res / dof)
    # reduced chi2 with the measurement floor as the data error
    sigma_meas = max(std_err, eps)
    chi2_red = float(np.sum((resid / sigma_meas) ** 2) / dof)

    return PolyFitResult(degree=deg2, coeffs=coeffs, bic=bic2, bic_pass1=bic1,
                         degree_pass1=deg1, inliers=inliers, y_model=y_model,
                         resid=resid, R2=R2, chi2_red=chi2_red, std_err=std_err,
                         threshold=threshold)


# --------------------------------------------------------------------------- #
#  Time-shift measurement                                                     #
# --------------------------------------------------------------------------- #

def _parabolic_peak(cc, k):
    """Sub-sample offset of the maximum at index k (parabola through 3 points)."""
    if k <= 0 or k >= len(cc) - 1:
        return 0.0
    y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
    den = y0 - 2.0 * y1 + y2
    if den >= 0:  # not a maximum (flat or convex)
        return 0.0
    return 0.5 * (y0 - y2) / den


def measure_shift(data, ref, fs, max_lag):
    """
    Normalised cross-correlation of data vs ref restricted to |lag| <= max_lag (s).

    :return: (shift_s, cc_max). shift > 0 -> data is late with respect to ref.
    """
    a = np.asarray(data, dtype=float) - np.mean(data)
    b = np.asarray(ref, dtype=float) - np.mean(ref)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan, 0.0
    cc = correlate(a, b, mode="full", method="fft") / (na * nb)
    lags = correlation_lags(len(a), len(b), mode="full")
    max_lag_n = int(np.floor(max_lag * fs)) if max_lag else np.max(np.abs(lags))
    sel = np.abs(lags) <= max_lag_n
    cc_s, lag_s = cc[sel], lags[sel]
    k = int(np.argmax(cc_s))
    delta = _parabolic_peak(cc_s, k)
    return (lag_s[k] + delta) / fs, float(cc_s[k])


def _fourier_shift(x, shift_s, fs):
    """Delay x by shift_s seconds (sub-sample, circular, zero-padded to 2n)."""
    n = len(x)
    nfft = 2 * n
    X = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return np.fft.irfft(X * np.exp(-2j * np.pi * f * shift_s), nfft)[:n]


def _gv_mask(npts, fs, dist_m, vmin, vmax, taper_s=None):
    """
    Group-velocity mask on both branches of a correlation whose zero lag is the
    central sample. Cosine tapers at the window edges.
    """
    c = npts // 2
    t = (np.arange(npts) - c) / fs
    t1, t2 = dist_m / (vmax * 1e3), dist_m / (vmin * 1e3)
    taper_s = taper_s if taper_s is not None else max(0.1 * (t2 - t1), 2.0 / fs)
    at = np.abs(t)
    m = np.zeros(npts)
    m[(at >= t1) & (at <= t2)] = 1.0
    lo = (at >= t1 - taper_s) & (at < t1)
    hi = (at > t2) & (at <= t2 + taper_s)
    m[lo] = 0.5 * (1 - np.cos(np.pi * (at[lo] - (t1 - taper_s)) / taper_s))
    m[hi] = 0.5 * (1 + np.cos(np.pi * (at[hi] - t2) / taper_s))
    return m


# --------------------------------------------------------------------------- #
#  Daily-stack driver                                                         #
# --------------------------------------------------------------------------- #

@dataclass
class ClockDriftConfig:
    freqmin: Optional[float] = 0.05
    freqmax: Optional[float] = 0.2
    corners: int = 4
    reference: object = "mean"         # "mean" or integer window index
    ref_iterations: int = 1            # re-align & re-stack the "mean" reference
    max_lag: float = 5.0               # s
    mode: str = "branches"             # "branches" (clock-only, default) or "full" (ISP)
    vmin: Optional[float] = None       # km/s, group-velocity window (needs distance)
    vmax: Optional[float] = None       # km/s
    min_cc: float = 0.5
    deg_min: int = 1
    deg_max: int = 4
    outlier_k: float = 3.0
    weighted: bool = True
    plot: bool = True


@dataclass
class ClockDriftResult:
    name: str
    dates: np.ndarray
    shifts: np.ndarray
    cc: np.ndarray
    used: np.ndarray                  # passed the min_cc filter
    fit: Optional[PolyFitResult]
    ref: object
    skew: List[float] = field(default_factory=list)
    distance_km: float = np.nan
    fs: float = np.nan


class ClockDrift:

    def __init__(self, config: ClockDriftConfig = None, inventory=None):
        self.cfg = config or ClockDriftConfig()
        self.inventory = inventory

    # ---------------------------- I/O --------------------------------------
    @staticmethod
    def read_daily(path):
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, dict) or "stream" not in obj or "dates" not in obj:
            raise ValueError(f"{path} is not a daily-stack pickle ({{'dates', 'stream'}})")
        return np.asarray(obj["dates"], dtype=float), obj["stream"]

    def _skew_from_inventory(self, pair):
        """ISP convention: station description '<anything>_<skew>'."""
        if self.inventory is None:
            return []
        skew = []
        try:
            for sta in pair.split("_")[:2]:
                desc = self.inventory.select(station=sta)[0][0].description
                skew.append(float(desc.split("_")[1]))
        except Exception:
            return []
        return skew

    # ------------------------- processing ----------------------------------
    def _prepare(self, tr, dist_m):
        cfg = self.cfg
        tr = tr.copy()
        tr.data = np.asarray(tr.data, dtype=float)
        tr.detrend("demean")
        tr.taper(max_percentage=0.05)
        if cfg.freqmin and cfg.freqmax:
            tr.filter("bandpass", freqmin=cfg.freqmin, freqmax=cfg.freqmax,
                      corners=cfg.corners, zerophase=True)
        elif cfg.freqmax:
            tr.filter("lowpass", freq=cfg.freqmax, corners=cfg.corners, zerophase=True)
        elif cfg.freqmin:
            tr.filter("highpass", freq=cfg.freqmin, corners=cfg.corners, zerophase=True)
        if cfg.vmin and cfg.vmax and np.isfinite(dist_m) and dist_m > 0:
            tr.data = tr.data * _gv_mask(tr.stats.npts, tr.stats.sampling_rate, dist_m, cfg.vmin, cfg.vmax)
        return tr.data

    def _shift(self, data, ref, fs):
        if self.cfg.mode == "full":
            return measure_shift(data, ref, fs, self.cfg.max_lag)
        if self.cfg.mode == "branches":
            # A clock error moves both branches the same way in absolute time;
            # once the acausal branch is time-reversed its shift changes sign.
            # A velocity change stretches both branches -> same sign after the
            # reversal and cancels in the difference.
            c = len(data) // 2
            sc, ccc = measure_shift(data[c:], ref[c:], fs, self.cfg.max_lag)
            sa, cca = measure_shift(data[:c + 1][::-1], ref[:c + 1][::-1], fs, self.cfg.max_lag)
            return 0.5 * (sc - sa), 0.5 * (ccc + cca)
        raise ValueError(f"Unknown mode '{self.cfg.mode}' (use 'full' or 'branches')")

    def _measure_all(self, windows, ref, fs):
        shifts, ccs = np.empty(len(windows)), np.empty(len(windows))
        for i, w in enumerate(windows):
            shifts[i], ccs[i] = self._shift(w, ref, fs)
        return shifts, ccs

    def process_file(self, path) -> ClockDriftResult:
        cfg = self.cfg
        dates, st = self.read_daily(path)
        if len(st) != len(dates):
            raise ValueError(f"{path}: {len(st)} traces but {len(dates)} dates")
        if len(st) < 2:
            raise ValueError(f"{path}: need at least 2 windows, found {len(st)}")

        tr0 = st[0]
        fs = tr0.stats.sampling_rate
        try:
            dist_m = float(tr0.stats.mseed["geodetic"][0])
        except Exception:
            dist_m = np.nan

        npts = min(tr.stats.npts for tr in st)
        windows = np.array([self._prepare(tr, dist_m)[:npts] for tr in st])

        if isinstance(cfg.reference, str) and cfg.reference.lower() == "mean":
            norms = np.linalg.norm(windows, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            ref = np.mean(windows / norms, axis=0)
            ref_label = "mean"
        else:
            idx = int(cfg.reference)
            if not -len(st) <= idx < len(st):
                raise ValueError(f"reference index {idx} out of range (0..{len(st) - 1})")
            ref = windows[idx]
            ref_label = float(dates[idx])

        shifts, ccs = self._measure_all(windows, ref, fs)

        # Refine the "mean" reference: undo the measured shifts, re-stack the
        # good windows and measure again. The plain mean is smeared by the very
        # drift we are measuring; the aligned one is sharp.
        if ref_label == "mean":
            for _ in range(max(int(cfg.ref_iterations), 0)):
                good = np.isfinite(shifts) & (ccs >= cfg.min_cc)
                if np.count_nonzero(good) < 2:
                    break
                aligned = np.array([_fourier_shift(windows[i], -shifts[i], fs) for i in np.where(good)[0]])
                norms = np.linalg.norm(aligned, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                ref = np.mean(aligned / norms, axis=0)
                shifts, ccs = self._measure_all(windows, ref, fs)

        used = np.isfinite(shifts) & (ccs >= cfg.min_cc)

        name = os.path.basename(path)
        if name.endswith("_daily"):
            name = name[:-len("_daily")]

        fit = None
        if np.count_nonzero(used) >= cfg.deg_min + 2:
            # measurement floor ~ 1% of a sample: avoids log(0) for drift-free pairs
            fit = fit_polynomial_bic(dates[used], shifts[used],
                                     weights=ccs[used] if cfg.weighted else None,
                                     deg_min=cfg.deg_min, deg_max=cfg.deg_max,
                                     outlier_k=cfg.outlier_k, eps=0.01 / fs)
            # expand the inlier mask back to all windows
            mask = np.zeros(len(st), dtype=bool)
            mask[np.where(used)[0][fit.inliers]] = True
            fit.inliers = mask

        return ClockDriftResult(name=name, dates=dates, shifts=shifts, cc=ccs, used=used,
                                fit=fit, ref=ref_label,
                                skew=self._skew_from_inventory(tr0.stats.station),
                                distance_km=dist_m / 1e3, fs=fs)

    # --------------------------- output -----------------------------------
    @staticmethod
    def to_isp_dict(res: ClockDriftResult):
        """Same keys as ISP's plot_fit output, plus the BIC/outlier information."""
        out = {"Dates": res.dates.tolist(), "Ref": res.ref, "skew": res.skew,
               "lag_raw": res.shifts, "cc_all": res.cc, "used": res.used,
               "distance_km": res.distance_km, "sampling_rate": res.fs}
        f = res.fit
        if f is None:
            out.update({res.name: None, "status": "not enough windows above min_cc"})
            return out
        sel = f.inliers
        out.update({
            res.name: f.coeffs.tolist(),          # ascending, as ISP (np.flip(p))
            "Dates_selected": res.dates[sel],
            "Drift": res.shifts[sel],
            "R2": f.R2, "resid": f.resid, "chi2_red": f.chi2_red, "std_err": f.std_err,
            "cross_correlation": res.cc[sel],
            "model": f.model(), "y_model": f.y_model,
            "degree": f.degree, "BIC": f.bic,
            "degree_pass1": f.degree_pass1, "BIC_pass1": f.bic_pass1,
            "outliers": res.dates[res.used & ~sel], "outlier_threshold": f.threshold,
            "status": "ok",
        })
        return out

    @staticmethod
    def plot(res: ClockDriftResult, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax, axb) = plt.subplots(1, 2, figsize=(11, 4.5),
                                      gridspec_kw={"width_ratios": [3, 1]}, layout="constrained")
        d, s, cc = res.dates, res.shifts, res.cc
        rej = ~res.used
        ax.scatter(d[rej], s[rej], marker=".", color="0.7", label="CC < min_cc")
        if res.fit is not None:
            inl = res.fit.inliers
            out = res.used & ~inl
            pts = ax.scatter(d[inl], s[inl], c=cc[inl], vmin=0, vmax=1, edgecolors="k",
                             s=24, cmap="viridis", label="inliers")
            ax.scatter(d[out], s[out], marker="x", color="red", s=40, label="outliers")
            xx = np.linspace(d.min(), d.max(), 400)
            ax.plot(xx, res.fit(xx), color="red", lw=1.2,
                    label=f"deg {res.fit.degree}, R²={res.fit.R2:.3f}, σ={res.fit.std_err * 1e3:.1f} ms")
            fig.colorbar(pts, ax=ax, label="CC")
            for bic, lab, mk in ((res.fit.bic_pass1, "pass 1", "o--"), (res.fit.bic, "pass 2", "s-")):
                degs = sorted(bic)
                axb.plot(degs, [bic[k] for k in degs], mk, label=lab)
            axb.axvline(res.fit.degree, color="red", lw=0.8)
            axb.set_xlabel("Degree")
            axb.set_ylabel("BIC")
            axb.legend(fontsize=8)
        else:
            axb.set_axis_off()
        ax.set_xlabel("Day")
        ax.set_ylabel("Shift [s]")
        ax.set_title(f"{res.name}  (ref = {res.ref})")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
        fig.savefig(path, dpi=150)
        plt.close(fig)

    # --------------------------- batch -------------------------------------
    @staticmethod
    def list_daily_files(input_path, channels=None, stations=None):
        files = []
        for top, _, names in os.walk(input_path):
            for n in names:
                if not n.endswith("_daily"):
                    continue
                parts = n[:-len("_daily")].split(".")
                if len(parts) < 3:
                    continue
                pair, chn = parts[1], parts[2]
                if channels and chn not in channels:
                    continue
                if stations:
                    s1, _, s2 = pair.partition("_")
                    if s1 not in stations and s2 not in stations:
                        continue
                if pair.split("_")[0] == pair.split("_")[-1]:
                    continue  # autocorrelations carry no relative clock information
                files.append(os.path.join(top, n))
        return sorted(files)

    def run(self, input_path, output_path, channels=None, stations=None):
        os.makedirs(output_path, exist_ok=True)
        files = self.list_daily_files(input_path, channels, stations)
        if not files:
            print(f"No *_daily files found in {input_path}")
            return []
        rows = []
        for f in files:
            try:
                res = self.process_file(f)
            except Exception as e:
                print(f"[skip] {os.path.basename(f)}: {e}")
                continue
            with open(os.path.join(output_path, res.name), "wb") as fh:
                pickle.dump(self.to_isp_dict(res), fh)
            if self.cfg.plot:
                self.plot(res, os.path.join(output_path, res.name + ".png"))
            if res.fit is None:
                print(f"{res.name}: not enough windows with CC >= {self.cfg.min_cc}")
                rows.append((res.name, -1, np.nan, np.nan, int(res.used.sum()), 0, ""))
                continue
            fr = res.fit
            n_out = int((res.used & ~fr.inliers).sum())
            coeffs = " ".join(f"{c:.6e}" for c in fr.coeffs)
            print(f"{res.name}: degree {fr.degree} (pass1 {fr.degree_pass1}), "
                  f"R2={fr.R2:.3f}, std={fr.std_err * 1e3:.2f} ms, outliers={n_out}")
            rows.append((res.name, fr.degree, fr.R2, fr.std_err, int(fr.inliers.sum()), n_out, coeffs))

        summary = os.path.join(output_path, "clock_summary.txt")
        with open(summary, "w") as fh:
            fh.write("# pair degree R2 std_err_s n_inliers n_outliers coeffs_ascending(c0 c1 ...)\n")
            for r in rows:
                fh.write(f"{r[0]} {r[1]} {r[2]:.4f} {r[3]:.6f} {r[4]} {r[5]} {r[6]}\n")
        print(f"Summary written to {summary}")
        return rows
