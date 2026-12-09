from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union, List, Any
from collections import defaultdict
import re
import pickle
import numpy as np
from obspy import Stream, Trace

# CPS reference scalings when the Earth model uses km, km/s, gm/cm^3
# (see fmech96.f and hpulse96 help)
REF_MOMENT_DYNE_CM = 1.0e20
REF_FORCE_DYNE = 1.0e15


def mw_to_m0_dyne_cm(mw: float) -> float:
    """
    Convert Mw to scalar seismic moment M0 (dyne-cm).

    CPS convention (Herrmann):
      Mw = (2/3) * (log10(M0[dyn*cm]) - 16.1)
    => M0 = 10 ** (1.5*Mw + 16.1)
    """
    return 10.0 ** (1.5 * float(mw) + 16.1)


def _deg2rad(x: float) -> float:
    return float(x) * np.pi / 180.0


def _safe_slug(s: str) -> str:
    """Filesystem-safe token (keep alnum, dot, dash, underscore)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_")


def _next_available_path(path: 'Path') -> 'Path':
    """If path exists, return path with __01, __02, ... appended before suffix."""
    if not path.exists():
        return path
    stem, suf = path.stem, path.suffix
    k = 1
    while True:
        cand = path.with_name(f"{stem}__{k:02d}{suf}")
        if not cand.exists():
            return cand
        k += 1


@dataclass(frozen=True)
class GreensToSeismogram:
    """
    Convert CPS Green's functions to synthetic seismograms (fmech96-parity).

    **Key scaling fix (matches Fortran fmech96):**
    CPS Green's functions produced by hspec96/hpulse96 are normalized to:
      - Moment = 1e20 dyne-cm
      - Force  = 1e15 dyne
    when the model uses km, km/s, gm/cm^3.

    Therefore, fmech96 scales user inputs by:
      xmom /= 1e20
      Fx,Fy,Fz /= 1e15
      Mij /= 1e20

    This class applies the same scaling so Python and Fortran outputs match in amplitude.

    Source families (specify exactly one)
    -------------------------------------
    - Double couple: strike_deg, dip_deg, rake_deg (+ optional M0/Mw)
    - Moment tensor: Mxx..Myz (+ optional M0/Mw if mt_is_normalized=True)
    - Point force: fx, fy, fz (dynes)
    - Explosion: explosion=True (+ optional M0/Mw)

    Output
    ------
    - output="ZNE" (default, like fmech96 default)
    - output="ZRT" (like fmech96 -ROT)

    Multi-block support
    -------------------
    If the input Green's Stream contains multiple sets (multiple distances and/or
    source/receiver depths), `synthesize()` can:
      - return a list of 3-trace Streams (one per set), or
      - return a nested dict: syn[evdep][stelev][distkm] -> Stream

    Block identity is read from `tr.stats["hpulse96"]` keys:
      - distkm (km), evdep (km), stelev (km)
    """

    needed_gfs_dc = ("ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD")
    needed_gfs_mt = ("ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD", "ZEX", "REX")
    needed_gfs_pf = ("ZHF", "RHF", "THF", "ZVF", "RVF")
    needed_gfs_ex = ("ZEX", "REX")

    def synthesize(
        self,
        st_gf: Stream,
        *,
        # Double couple
        strike_deg: Optional[float] = None,
        dip_deg: Optional[float] = None,
        rake_deg: Optional[float] = None,
        # Explosion
        explosion: bool = False,
        # Scalar moment controls (dyne-cm)
        M0: Optional[float] = None,
        Mw: Optional[float] = None,
        # Azimuths
        azimuth_deg: float = 0.0,                 # A: source -> station
        back_azimuth_deg: Optional[float] = None, # B: station -> source (needed for ZNE)
        output: str = "ZNE",
        # Point force (dynes), N/E/Down
        fx: Optional[float] = None,
        fy: Optional[float] = None,
        fz: Optional[float] = None,
        # Moment tensor elements (dyne-cm if absolute)
        Mxx: Optional[float] = None,
        Myy: Optional[float] = None,
        Mzz: Optional[float] = None,
        Mxy: Optional[float] = None,
        Mxz: Optional[float] = None,
        Myz: Optional[float] = None,
        mt_is_normalized: bool = False,
        # GF naming
        gf_key: str = "stats.channel",
        # splitting controls
        tol: float = 1e-6,
        carry_block_metadata: bool = True,
        # return / export options
        return_type: str = "list",  # "list" | "nested_dict"
        write_h5_outdir: Optional[Union[str, 'Path']] = None,
        h5_prefix: str = "",
        pickle_path: Optional[Union[str, 'Path']] = None,
    ) -> Union[List[Stream], Dict[float, Dict[float, Dict[float, Stream]]]]:

        output = output.upper().strip()
        if output not in ("ZRT", "ZNE"):
            raise ValueError("output must be 'ZRT' or 'ZNE'.")
        return_type = return_type.lower().strip()
        if return_type not in ("list", "nested_dict"):
            raise ValueError("return_type must be 'list' or 'nested_dict'.")

        blocks = self._split_by_hpulse96(st_gf, tol=tol)

        syn_list: List[Stream] = []
        for key, st_block in blocks:
            st_syn = self._synthesize_one(
                st_block,
                strike_deg=strike_deg,
                dip_deg=dip_deg,
                rake_deg=rake_deg,
                explosion=explosion,
                M0=M0,
                Mw=Mw,
                azimuth_deg=azimuth_deg,
                back_azimuth_deg=back_azimuth_deg,
                output=output,
                fx=fx, fy=fy, fz=fz,
                Mxx=Mxx, Myy=Myy, Mzz=Mzz, Mxy=Mxy, Mxz=Mxz, Myz=Myz,
                mt_is_normalized=mt_is_normalized,
                gf_key=gf_key,
            )

            if carry_block_metadata and key is not None:
                distkm, evdep, stelev = key
                for tr in st_syn:
                    hp = dict(tr.stats.get("hpulse96", {}) or {})
                    hp.update({"distkm": distkm, "evdep": evdep, "stelev": stelev})
                    tr.stats["hpulse96"] = hp

            syn_list.append(st_syn)

        if write_h5_outdir is not None:
            from pathlib import Path as _Path
            self._write_synthetics_h5(
                syn_list,
                outdir=_Path(write_h5_outdir),
                prefix=h5_prefix,
                include_starttime=False,
            )

        if return_type == "list":
            return syn_list

        syn_nested: Dict[float, Dict[float, Dict[float, Stream]]] = defaultdict(lambda: defaultdict(dict))
        for st_syn in syn_list:
            tr0 = st_syn[0]
            hp = tr0.stats.get("hpulse96", {}) or {}
            if not hp:
                raise ValueError("Cannot build nested_dict because output traces lack stats['hpulse96'].")
            evdep = float(hp["evdep"])
            stelev = float(hp["stelev"])
            distkm = float(hp["distkm"])
            syn_nested[evdep][stelev][distkm] = st_syn

        out_dict = {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in syn_nested.items()}

        if pickle_path is not None:
            from pathlib import Path as _Path
            p = _Path(pickle_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("wb") as fh:
                pickle.dump(out_dict, fh, protocol=pickle.HIGHEST_PROTOCOL)

        return out_dict

    # ----------------------------- Splitting ------------------------------

    def _split_by_hpulse96(self, st: Stream, *, tol: float) -> List[Tuple[Optional[Tuple[float, float, float]], Stream]]:
        any_hp = any(("hpulse96" in tr.stats) for tr in st)
        if not any_hp:
            return [(None, st.copy())]

        groups: Dict[Tuple[float, float, float], List[Trace]] = defaultdict(list)
        for tr in st:
            hp = tr.stats.get("hpulse96", {}) or {}
            if not hp:
                raise ValueError("Stream has traces without stats['hpulse96']; cannot split blocks reliably.")
            dist = float(hp.get("distkm"))
            hs = float(hp.get("evdep"))
            hr = float(hp.get("stelev"))
            key = (round(dist / tol) * tol, round(hs / tol) * tol, round(hr / tol) * tol)
            groups[key].append(tr)

        out: List[Tuple[Optional[Tuple[float, float, float]], Stream]] = []
        for key in sorted(groups.keys()):
            out.append((key, Stream(groups[key])))
        return out

    # ---------------------- Internal: one block ---------------------------

    def _synthesize_one(
        self,
        st_gf: Stream,
        *,
        strike_deg: Optional[float],
        dip_deg: Optional[float],
        rake_deg: Optional[float],
        explosion: bool,
        M0: Optional[float],
        Mw: Optional[float],
        azimuth_deg: float,
        back_azimuth_deg: Optional[float],
        output: str,
        fx: Optional[float],
        fy: Optional[float],
        fz: Optional[float],
        Mxx: Optional[float],
        Myy: Optional[float],
        Mzz: Optional[float],
        Mxy: Optional[float],
        Mxz: Optional[float],
        Myz: Optional[float],
        mt_is_normalized: bool,
        gf_key: str,
    ) -> Stream:
        gf = self._extract_greens(st_gf, gf_key=gf_key)

        # Resolve scalar moment in dyne-cm, then normalize like fmech96: xmom /= 1e20
        scalar_m0 = self._resolve_scalar_m0(M0=M0, Mw=Mw)
        scalar_m0_norm = scalar_m0 / REF_MOMENT_DYNE_CM

        # Determine source family
        has_mt = any(v is not None for v in (Mxx, Myy, Mzz, Mxy, Mxz, Myz))
        has_pf = any(v is not None for v in (fx, fy, fz))
        has_dc = (strike_deg is not None) or (dip_deg is not None) or (rake_deg is not None)

        families = [bool(explosion), has_pf, has_mt, has_dc]
        if sum(1 for x in families if x) != 1:
            raise ValueError(
                "Specify exactly one source family: "
                "explosion=True OR (fx,fy,fz) OR (Mxx..Myz) OR (strike,dip,rake)."
            )

        wZ, wR, wT, wP = self._weights_fmech96(
            gf=gf,
            azimuth_deg=azimuth_deg,
            explosion=explosion,
            scalar_m0_norm=scalar_m0_norm,
            fx=fx, fy=fy, fz=fz,
            strike_deg=strike_deg, dip_deg=dip_deg, rake_deg=rake_deg,
            Mxx=Mxx, Myy=Myy, Mzz=Mzz, Mxy=Mxy, Mxz=Mxz, Myz=Myz,
            mt_is_normalized=mt_is_normalized,
        )

        z = self._lincomb(gf, wZ)
        r = self._lincomb(gf, wR)
        t = self._lincomb(gf, wT)

        # Pressure trace — fmech96.f lines 444-455 + line 543.
        # wP keys are the P-GF names (PEX/PDD/PDS/PSS/PVF/PHF).
        # We only compute p when those GFs are actually present in the stream;
        # if none are available (ZRT-only file) p stays None and no P trace is added.
        # Line 543: xp(i) = -10000.0 * xp(i)
        #   -1     converts stress sign convention -> pressure
        #   10000  converts CPS mixed units (km, km/s, gm/cm^3) -> Pa
        p_keys_present = {k: v for k, v in wP.items() if k in gf}
        p = -10000.0 * self._lincomb(gf, p_keys_present) if p_keys_present else None

        out_zrt = self._build_output_stream(template_stream=st_gf, z=z, r=r, t=t, p=p)

        if output == "ZRT":
            return out_zrt

        if back_azimuth_deg is None:
            raise ValueError("output='ZNE' requires back_azimuth_deg (station->source azimuth).")
        return self._rotate_zrt_to_zne(out_zrt, back_azimuth_deg=back_azimuth_deg)

    # ------------------------- fmech96 core ------------------------------

    def _resolve_scalar_m0(self, *, M0: Optional[float], Mw: Optional[float]) -> float:
        if Mw is not None and M0 is not None:
            raise ValueError("Provide only one of M0 or Mw.")
        if Mw is not None:
            return mw_to_m0_dyne_cm(Mw)
        if M0 is not None:
            return float(M0)
        return 1.0  # fmech96 default

    def _lincomb(self, gf: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
        out: Optional[np.ndarray] = None
        for name, w in weights.items():
            if w == 0.0:
                continue
            if name not in gf:
                raise KeyError(f"Missing required Green's function '{name}' for linear combination.")
            if out is None:
                out = w * gf[name]
            else:
                out = out + w * gf[name]
        if out is None:
            any_arr = next(iter(gf.values()))
            return np.zeros_like(any_arr, dtype=np.float64)
        return out

    def _weights_fmech96(
        self,
        *,
        gf: Dict[str, np.ndarray],
        azimuth_deg: float,
        explosion: bool,
        scalar_m0_norm: float,
        fx: Optional[float],
        fy: Optional[float],
        fz: Optional[float],
        strike_deg: Optional[float],
        dip_deg: Optional[float],
        rake_deg: Optional[float],
        Mxx: Optional[float],
        Myy: Optional[float],
        Mzz: Optional[float],
        Mxy: Optional[float],
        Mxz: Optional[float],
        Myz: Optional[float],
        mt_is_normalized: bool,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
        phi = _deg2rad(azimuth_deg)
        cosa, sina = float(np.cos(phi)), float(np.sin(phi))
        cos2a, sin2a = float(np.cos(2 * phi)), float(np.sin(2 * phi))

        if explosion:
            self._require(gf, self.needed_gfs_ex)
            wZ = {"ZEX": float(scalar_m0_norm)}
            wR = {"REX": float(scalar_m0_norm)}
            wT = {}
            # fmech96.f j=16: xp += fz(4)*PEX  — fz(4)=xmom for explosion
            wP = {"PEX": float(scalar_m0_norm)}
            return wZ, wR, wT, wP

        if fx is not None or fy is not None or fz is not None:
            self._require(gf, self.needed_gfs_pf)
            if fx is None or fy is None or fz is None:
                raise ValueError("point_force requires fx, fy, fz (N,E,down) all specified (dynes).")

            # fmech96: fx /= 1e15, etc.
            fxn = float(fx) / REF_FORCE_DYNE
            fyn = float(fy) / REF_FORCE_DYNE
            fzn = float(fz) / REF_FORCE_DYNE

            fzh = fxn * cosa + fyn * sina
            fth = fxn * sina - fyn * cosa
            fzv = fzn

            wZ = {"ZHF": fzh, "ZVF": fzv}
            wR = {"RHF": fzh, "RVF": fzv}
            wT = {"THF": fth}
            # fmech96.f j=20: xp += forcez*PVF;  j=21: xp += fzh*PHF
            wP = {"PVF": fzv, "PHF": fzh}
            return wZ, wR, wT, wP

        if any(v is not None for v in (Mxx, Myy, Mzz, Mxy, Mxz, Myz)):
            self._require(gf, self.needed_gfs_mt)
            vals = (Mxx, Myy, Mzz, Mxy, Mxz, Myz)
            if any(v is None for v in vals):
                raise ValueError("moment_tensor requires all of Mxx,Myy,Mzz,Mxy,Mxz,Myz.")

            # fmech96 always divides tensor elements by 1e20
            if mt_is_normalized:
                # shape tensor scaled by scalar moment then normalized
                M11 = float(Mxx) * (scalar_m0_norm)
                M22 = float(Myy) * (scalar_m0_norm)
                M33 = float(Mzz) * (scalar_m0_norm)
                M12 = float(Mxy) * (scalar_m0_norm)
                M13 = float(Mxz) * (scalar_m0_norm)
                M23 = float(Myz) * (scalar_m0_norm)
            else:
                # absolute dyne-cm normalized by 1e20
                M11 = float(Mxx) / REF_MOMENT_DYNE_CM
                M22 = float(Myy) / REF_MOMENT_DYNE_CM
                M33 = float(Mzz) / REF_MOMENT_DYNE_CM
                M12 = float(Mxy) / REF_MOMENT_DYNE_CM
                M13 = float(Mxz) / REF_MOMENT_DYNE_CM
                M23 = float(Myz) / REF_MOMENT_DYNE_CM

            fz1 = -(M11 + M22) / 6.0 + M33 / 3.0
            fz2 = M13 * cosa + M23 * sina
            fz3 = 0.5 * (M11 - M22) * cos2a + M12 * sin2a
            fz4 = (M11 + M22 + M33) / 3.0

            ft2 = -M23 * cosa + M13 * sina
            ft3 = 0.5 * (M11 - M22) * sin2a - M12 * cos2a

            wZ = {"ZDD": fz1, "ZDS": fz2, "ZSS": fz3, "ZEX": fz4}
            wR = {"RDD": fz1, "RDS": fz2, "RSS": fz3, "REX": fz4}
            wT = {"TDS": ft2, "TSS": ft3}
            # fmech96.f j=16..19: xp += fz(4)*PEX + fz(1)*PDD + fz(2)*PDS + fz(3)*PSS
            wP = {"PEX": fz4, "PDD": fz1, "PDS": fz2, "PSS": fz3}
            return wZ, wR, wT, wP

        # Double couple
        self._require(gf, self.needed_gfs_dc)
        if strike_deg is None or dip_deg is None or rake_deg is None:
            raise ValueError("double_couple requires strike_deg, dip_deg, rake_deg.")

        strike = _deg2rad(strike_deg)
        dip = _deg2rad(dip_deg)
        rake = _deg2rad(rake_deg)

        # slip vector, 3=down
        f1v = float(np.cos(rake) * np.cos(strike) + np.sin(rake) * np.cos(dip) * np.sin(strike))
        f2v = float(np.cos(rake) * np.sin(strike) - np.sin(rake) * np.cos(dip) * np.cos(strike))
        f3v = float(-np.sin(rake) * np.sin(dip))

        # fault normal, 3=down
        v1 = float(-np.sin(strike) * np.sin(dip))
        v2 = float(np.cos(strike) * np.sin(dip))
        v3 = float(-np.cos(dip))

        fz1 = f3v * v3
        fz2 = (f1v * v3 + f3v * v1) * cosa + (f2v * v3 + f3v * v2) * sina
        fz3 = (f1v * v1 - f2v * v2) * cos2a + (f1v * v2 + f2v * v1) * sin2a

        ft2 = (f1v * v3 + f3v * v1) * sina - (f2v * v3 + f3v * v2) * cosa
        ft3 = (f1v * v1 - f2v * v2) * sin2a - (f1v * v2 + f2v * v1) * cos2a

        mom = float(scalar_m0_norm)  # normalized by 1e20, like fmech96 xmom/=1e20
        wZ = {"ZDD": mom * fz1, "ZDS": mom * fz2, "ZSS": mom * fz3}
        wR = {"RDD": mom * fz1, "RDS": mom * fz2, "RSS": mom * fz3}
        wT = {"TDS": mom * ft2, "TSS": mom * ft3}
        # fmech96.f j=17..19: xp += fz(1)*PDD + fz(2)*PDS + fz(3)*PSS  (fz(4)=0 for DC)
        wP = {"PDD": mom * fz1, "PDS": mom * fz2, "PSS": mom * fz3}
        return wZ, wR, wT, wP

    # ------------------------ Utility / I/O -------------------------------

    def _extract_greens(self, st: Stream, *, gf_key: str) -> Dict[str, np.ndarray]:
        def get_key(tr: Trace) -> str:
            obj: Any = tr
            for part in gf_key.split("."):
                obj = getattr(obj, part)
            return str(obj).strip()

        gf: Dict[str, np.ndarray] = {}
        for tr in st:
            name = get_key(tr)
            if name in gf:
                raise ValueError(
                    f"Duplicate Green's function '{name}' detected in a block. "
                    "You likely passed a multi-distance/depth stream without splitting."
                )
            gf[name] = tr.data.astype(np.float64, copy=False)
        return gf

    def _require(self, gf: Dict[str, np.ndarray], needed: Tuple[str, ...]) -> None:
        missing = [k for k in needed if k not in gf]
        if missing:
            raise KeyError(f"Missing required Green's functions: {missing}")

    def _build_output_stream(self, template_stream: Stream, *, z: np.ndarray, r: np.ndarray, t: np.ndarray, p: Optional[np.ndarray] = None) -> Stream:
        tr0 = template_stream[0]
        for arr, name in ((z, "Z"), (r, "R"), (t, "T")):
            if arr.shape != tr0.data.shape:
                raise ValueError(f"Output {name} has shape {arr.shape}, expected {tr0.data.shape}.")

        trZ = tr0.copy()
        trR = tr0.copy()
        trT = tr0.copy()

        trZ.data = z.astype(tr0.data.dtype, copy=False)
        trR.data = r.astype(tr0.data.dtype, copy=False)
        trT.data = t.astype(tr0.data.dtype, copy=False)

        trZ.stats.channel = "Z"
        trR.stats.channel = "R"
        trT.stats.channel = "T"

        traces = [trZ, trR, trT]
        if p is not None:
            if p.shape != tr0.data.shape:
                raise ValueError(f"Output P has shape {p.shape}, expected {tr0.data.shape}.")
            trP = tr0.copy()
            trP.data = p.astype(tr0.data.dtype, copy=False)
            trP.stats.channel = "P"
            traces.append(trP)

        return Stream(traces=traces)

    def _rotate_zrt_to_zne(self, st_zrt: Stream, *, back_azimuth_deg: float) -> Stream:
        baz = _deg2rad(back_azimuth_deg)
        c, s = np.cos(baz), np.sin(baz)

        trZ = st_zrt.select(channel="Z")[0]
        trR = st_zrt.select(channel="R")[0]
        trT = st_zrt.select(channel="T")[0]

        R = trR.data.astype(np.float64, copy=False)
        T = trT.data.astype(np.float64, copy=False)

        N = -R * c + T * s
        E = -R * s - T * c

        trN = trZ.copy()
        trE = trZ.copy()
        trN.data = N.astype(trZ.data.dtype, copy=False)
        trE.data = E.astype(trZ.data.dtype, copy=False)
        trN.stats.channel = "N"
        trE.stats.channel = "E"

        traces = [trZ.copy(), trN, trE]
        # Pressure is a scalar field — it does not rotate with azimuth.
        # Carry the P trace through unchanged (fmech96 never rotates xp).
        p_traces = st_zrt.select(channel="P")
        if p_traces:
            traces.append(p_traces[0].copy())

        return Stream(traces)

    def _write_synthetics_h5(
        self,
        syn_list: List[Stream],
        *,
        outdir: 'Path',
        prefix: str = "",
        include_starttime: bool = False,
    ) -> List['Path']:
        from pathlib import Path as _Path
        outdir = _Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        written: List[_Path] = []

        for st_syn in syn_list:
            for tr in st_syn:
                hp = tr.stats.get("hpulse96", {}) or {}
                dist = hp.get("distkm", None)
                hs = hp.get("evdep", None)
                hr = hp.get("stelev", None)

                tags: List[str] = []
                if dist is not None:
                    tags.append(f"r{float(dist):.3f}km")
                if hs is not None:
                    tags.append(f"hs{float(hs):.3f}km")
                if hr is not None:
                    tags.append(f"hr{float(hr):.3f}km")
                if include_starttime:
                    tags.append(f"t{tr.stats.starttime.timestamp:.3f}")

                base = _safe_slug(tr.id)
                if prefix:
                    base = _safe_slug(prefix) + "__" + base

                fname = base
                if tags:
                    fname += "__" + "__".join(tags)
                fname += ".h5"

                path = _next_available_path(outdir / fname)
                Stream([tr]).write(str(path), format="H5")
                written.append(path)

        return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    import argparse
    import glob

    p = argparse.ArgumentParser(
        prog="synthetic",
        description="Python port of Herrmann FMECH96 (CPS V). "
                    "Reads hpulse96 Green's functions and synthesizes seismograms.",
        epilog="Units: Moment in dyne-cm (or use -MW), Forces in dynes. "
               "Output in cm, cm/s, or cm/s² (from input GFs)."
    )

    # Source type (mutually exclusive)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("-DC", dest="source_type", action="store_const", const="dc",
                     help="Double couple (requires -D -S -R)")
    src.add_argument("-E", dest="source_type", action="store_const", const="explosion",
                     help="Explosion")
    src.add_argument("-MT", dest="source_type", action="store_const", const="mt",
                     help="Moment tensor (requires -XX -YY -ZZ -XY -XZ -YZ)")
    src.add_argument("-PF", dest="source_type", action="store_const", const="pf",
                     help="Point force (requires -FX -FY -FZ)")

    # Double couple parameters
    p.add_argument("-D", dest="dip", type=float, metavar="DIP",
                   help="Dip angle (degrees)")
    p.add_argument("-S", dest="strike", type=float, metavar="STRIKE",
                   help="Strike angle (degrees)")
    p.add_argument("-R", dest="rake", type=float, metavar="RAKE",
                   help="Rake angle (degrees)")

    # Moment tensor elements
    p.add_argument("-XX", dest="Mxx", type=float, metavar="MXX", help="Mxx (dyne-cm)")
    p.add_argument("-YY", dest="Myy", type=float, metavar="MYY", help="Myy (dyne-cm)")
    p.add_argument("-ZZ", dest="Mzz", type=float, metavar="MZZ", help="Mzz (dyne-cm)")
    p.add_argument("-XY", dest="Mxy", type=float, metavar="MXY", help="Mxy (dyne-cm)")
    p.add_argument("-XZ", dest="Mxz", type=float, metavar="MXZ", help="Mxz (dyne-cm)")
    p.add_argument("-YZ", dest="Myz", type=float, metavar="MYZ", help="Myz (dyne-cm)")

    # Point force components
    p.add_argument("-FX", dest="fx", type=float, metavar="FX", help="Force North (dynes)")
    p.add_argument("-FY", dest="fy", type=float, metavar="FY", help="Force East (dynes)")
    p.add_argument("-FZ", dest="fz", type=float, metavar="FZ", help="Force Down (dynes)")

    # Scalar moment
    mom = p.add_mutually_exclusive_group()
    mom.add_argument("-M0", dest="M0", type=float, metavar="M0",
                     help="Scalar moment (dyne-cm, default 1e20)")
    mom.add_argument("-MW", dest="Mw", type=float, metavar="MW",
                     help="Moment magnitude")

    # Azimuths
    p.add_argument("-A", dest="azimuth", type=float, default=0.0, metavar="AZ",
                   help="Source→station azimuth (degrees, default 0)")
    p.add_argument("-B", dest="back_azimuth", type=float, metavar="BAZ",
                   help="Station→source azimuth (degrees, required for ZNE)")

    # Output orientation
    p.add_argument("-ROT", dest="rotation", action="store_true",
                   help="Output Z, R, T components (default: Z, N, E)")

    # I/O
    p.add_argument("--grn", required=True, metavar="PATTERN",
                   help="Input Green's function files (glob pattern)")
    p.add_argument("--out", default="synthetic_output", metavar="DIR",
                   help="Output directory (default: synthetic_output)")
    p.add_argument("--prefix", default="", metavar="PREFIX",
                   help="Output filename prefix")

    args = p.parse_args()

    # Validate source-specific parameters
    if args.source_type == "dc":
        if args.dip is None or args.strike is None or args.rake is None:
            p.error("Double couple (-DC) requires -D, -S, and -R")
    elif args.source_type == "mt":
        if any(v is None for v in (args.Mxx, args.Myy, args.Mzz, args.Mxy, args.Mxz, args.Myz)):
            p.error("Moment tensor (-MT) requires -XX, -YY, -ZZ, -XY, -XZ, -YZ")
    elif args.source_type == "pf":
        if args.fx is None or args.fy is None or args.fz is None:
            p.error("Point force (-PF) requires -FX, -FY, -FZ")

    # Set output orientation
    output = "ZRT" if args.rotation else "ZNE"

    # Validate BAZ for ZNE
    if output == "ZNE" and args.back_azimuth is None:
        p.error("ZNE output requires -B (back azimuth). Use -ROT for ZRT output.")

    # Read Green's functions
    from obspy import read
    grn_files = sorted(glob.glob(args.grn))
    if not grn_files:
        p.error(f"No files matched pattern: {args.grn}")

    print(f"Reading {len(grn_files)} Green's function files...")
    st_gf = Stream()
    for f in grn_files:
        st_gf += read(f)
    print(f"  Loaded {len(st_gf)} traces")

    # Build source parameters
    kwargs = {
        "output": output,
        "azimuth_deg": args.azimuth,
        "back_azimuth_deg": args.back_azimuth,
        "write_h5_outdir": args.out,
        "h5_prefix": args.prefix,
        "return_type": "list",
    }

    if args.source_type == "dc":
        kwargs.update({"strike_deg": args.strike, "dip_deg": args.dip, "rake_deg": args.rake})
    elif args.source_type == "explosion":
        kwargs["explosion"] = True
    elif args.source_type == "mt":
        kwargs.update({
            "Mxx": args.Mxx, "Myy": args.Myy, "Mzz": args.Mzz,
            "Mxy": args.Mxy, "Mxz": args.Mxz, "Myz": args.Myz
        })
    elif args.source_type == "pf":
        kwargs.update({"fx": args.fx, "fy": args.fy, "fz": args.fz})

    if args.M0 is not None:
        kwargs["M0"] = args.M0
    if args.Mw is not None:
        kwargs["Mw"] = args.Mw

    # Synthesize
    print("Synthesizing seismograms...")
    syn_list = GreensToSeismogram().synthesize(st_gf, **kwargs)

    # Print summary
    total_traces = sum(len(st) for st in syn_list)
    print(f"Wrote {total_traces} synthetic traces → {args.out}/")
    for st in syn_list[:3]:
        for tr in st:
            hp = tr.stats.get("hpulse96", {}) or {}
            dist = hp.get("distkm", "?")
            hs = hp.get("evdep", "?")
            hr = hp.get("stelev", "?")
            print(f"  {tr.id}  r={dist}km hs={hs}km hr={hr}km  "
                  f"npts={tr.stats.npts}  dt={tr.stats.delta:.4f}s")
    if len(syn_list) > 3:
        print(f"  ... ({len(syn_list) - 3} more blocks)")


if __name__ == "__main__":
    _cli()