"""
Tests for fk-synthetics.   pytest -q tests
Kernel tests are skipped when the Fortran extension was not built.
"""
import filecmp
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# fk-synthetics is an optional SurfQuake package: when it is not installed
# (e.g. a plain `pytest` from the SurfQuakeCore root) skip these tests.
fk = pytest.importorskip("fk_synthetics")
from fk_synthetics.runner import HSpec96, DistanceSpec, SourceDepths  # noqa: E402

HERE = Path(__file__).parent
CRUST = HERE / "model_crust.d"
WATER = HERE / "model_water.d"
needs_kernel = pytest.mark.skipif(not fk.HAS_HSPEC96, reason="hspec96 kernel not built")


def _window(tr, t1, t2):
    t = tr.stats.starttime.timestamp + np.arange(tr.stats.npts) * tr.stats.delta
    return tr.data[(t >= t1) & (t < t2)]


def _greens(workdir, model, dists, hs, hr, **run_kw):
    from fk_synthetics.hpulse96 import HPulse96, read_hspec96_grn
    h = HSpec96(workdir=workdir)
    h.prepare(model, [DistanceSpec(d, 0.25, 512) for d in dists],
              src_depth_km=hs, rec_depth_km=hr)
    grn = h.run_hspec(**run_kw)
    g = read_hspec96_grn(grn)
    st = HPulse96(pulse_type="triangular", ntau=4, idva=0).run(g)
    return grn, g, st


def test_python_getmod():
    from fk_synthetics.getmod import getmod
    m = getmod(str(WATER))
    assert m.ierr == 0 and m.mmax == 5 and m.b[0] == 0.0


def test_gttdtdp_fluid_layer_matches_finite_difference():
    """Regression: fluid layer used to raise ZeroDivisionError in detadp()."""
    H = importlib.import_module("fk_synthetics.hprep96")
    tm = H._build_timodel(H._getmod(str(WATER)))

    def T(p):
        w = complex(p)
        t, d, _ = H.gttdtdp(tm, 1.0, w * w, 1.0, w, w, 1, 30.0, 1, 2)
        return t, d

    for p in (0.05, 0.1, 0.15):
        d = T(p)[1]
        fd = (T(p + 1e-6)[0] - T(p - 1e-6)[0]) / 2e-6
        assert abs(d.real - fd.real) < 1e-6 * abs(fd.real)


@needs_kernel
def test_crust_first_arrivals(tmp_path):
    _, g, st = _greens(tmp_path, CRUST, [50.0, 100.0], 10.0, 0.0)
    assert len(g["blocks"]) == 2 and len(st) == 30
    for d in (50.0, 100.0):
        sel = [t for t in st if t.stats.hpulse96["distkm"] == d]
        zex = next(t for t in sel if t.stats.channel == "ZEX")
        tss = next(t for t in sel if t.stats.channel == "TSS")
        tp, ts = zex.stats.hpulse96["TP"], tss.stats.hpulse96["TSH"]
        for tr, ta in ((zex, tp), (tss, ts)):
            amax = np.abs(tr.data).max()
            assert np.abs(_window(tr, 0, tp - 1)).max() < 0.03 * amax
            assert np.abs(_window(tr, ta - 0.5, ta + 3)).max() > 0.25 * amax


@needs_kernel
@pytest.mark.parametrize("hs, hr, pressure", [(10.0, 2.0, False),   # sea floor
                                              (10.0, 1.0, True),    # in the water
                                              (1.0, 2.0, False)])   # source in water
def test_water_column(tmp_path, hs, hr, pressure):
    _, _, st = _greens(tmp_path, WATER, [30.0, 60.0], hs, hr)
    assert ("PEX" in {t.stats.channel for t in st}) == pressure
    assert all(np.isfinite(t.data).all() for t in st)


@needs_kernel
def test_dc_equals_moment_tensor(tmp_path):
    from fk_synthetics.synthetic import GreensToSeismogram
    _, _, st = _greens(tmp_path, CRUST, [60.0], 10.0, 0.0)
    s, d, r = np.radians([30.0, 60.0, 75.0])
    Mxx = -(np.sin(d)*np.cos(r)*np.sin(2*s) + np.sin(2*d)*np.sin(r)*np.sin(s)**2)
    Mxy = np.sin(d)*np.cos(r)*np.cos(2*s) + 0.5*np.sin(2*d)*np.sin(r)*np.sin(2*s)
    Mxz = -(np.cos(d)*np.cos(r)*np.cos(s) + np.cos(2*d)*np.sin(r)*np.sin(s))
    Myy = np.sin(d)*np.cos(r)*np.sin(2*s) - np.sin(2*d)*np.sin(r)*np.cos(s)**2
    Myz = -(np.cos(d)*np.cos(r)*np.sin(s) - np.cos(2*d)*np.sin(r)*np.cos(s))
    Mzz = np.sin(2*d)*np.sin(r)
    m0, g = 1e23, GreensToSeismogram()
    dc = g.synthesize(st, strike_deg=30, dip_deg=60, rake_deg=75, M0=m0,
                      azimuth_deg=40, output="ZRT")
    mt = g.synthesize(st, Mxx=Mxx*m0, Myy=Myy*m0, Mzz=Mzz*m0, Mxy=Mxy*m0,
                      Mxz=Mxz*m0, Myz=Myz*m0, azimuth_deg=40, output="ZRT")
    for a, b in zip(dc[0], mt[0]):
        np.testing.assert_allclose(a.data, b.data, atol=1e-4 * np.abs(a.data).max())


@needs_kernel
def test_isolated_equals_in_process(tmp_path):
    a, _, _ = _greens(tmp_path / "a", CRUST, [40.0], 8.0, 0.0, isolated=True)
    b, _, _ = _greens(tmp_path / "b", CRUST, [40.0], 8.0, 0.0, isolated=False)
    assert filecmp.cmp(a, b, shallow=False)


@needs_kernel
def test_long_model_path(tmp_path):
    """hspec96 reads the model name into character*80."""
    deep = tmp_path / ("x" * 60) / ("y" * 60)
    deep.mkdir(parents=True)
    model = deep / "model_crust.d"
    model.write_bytes(CRUST.read_bytes())
    _greens(tmp_path / "w", model, [40.0], 8.0, 0.0)


@needs_kernel
def test_fortran_stop_raises_instead_of_killing_python(tmp_path):
    (tmp_path / "hspec96.dat").write_text(
        "    0    0    0\n  2.5000e+00  2.5000e-01\n  512    1  257\n    2\n   10\nmissing.d\n")
    with pytest.raises(fk.HSpec96Error):
        HSpec96(workdir=tmp_path).run_hspec()


@needs_kernel
def test_depth_ranges(tmp_path):
    from fk_synthetics.hpulse96 import read_hspec96_grn
    h = HSpec96(workdir=tmp_path)
    h.prepare(CRUST, [DistanceSpec(40.0, 0.25, 256)],
              src_depth=[SourceDepths(5.0, 15.0, 5.0)])
    g = read_hspec96_grn(h.run_hspec())
    assert sorted({b["hs_km"] for b in g["blocks"]}) == [5.0, 10.0, 15.0]


@needs_kernel
@pytest.mark.parametrize("out", ["./green", "./command_test/hspec96.dat"])
def test_cli_relative_paths(tmp_path, out):
    """`fk hspec96py` with relative paths; --out as a folder or as a .dat path."""
    ct = tmp_path / "command_test"
    ct.mkdir()
    (ct / "earth_model_slim.txt").write_bytes(CRUST.read_bytes())
    (ct / "distances.txt").write_text("30.0 0.25 256 0.0 0.0\n")
    cmd = [sys.executable, "-c", "import sys; from fk_synthetics.cli.main import main; main()",
           "hspec96py", "-d", "./command_test/distances.txt",
           "-M", "./command_test/earth_model_slim.txt", "--out", out]
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    folder = tmp_path / (out if not out.endswith(".dat") else Path(out).parent)
    assert (folder / "hspec96.dat").is_file()
    assert (folder / "hspec96.grn").stat().st_size > 0


# --------------------------------------------------------------------------
# hpulse96 -F: user-supplied pulse
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def grn_crust(tmp_path_factory):
    from fk_synthetics.hpulse96 import read_hspec96_grn
    if not fk.HAS_HSPEC96:
        pytest.skip("hspec96 kernel not built")
    h = HSpec96(workdir=tmp_path_factory.mktemp("userpulse"))
    h.prepare(CRUST, [DistanceSpec(40.0, 0.25, 512)], src_depth_km=10.0)
    return read_hspec96_grn(h.run_hspec())


def _write_pulse(path, x, dt):
    path.write_text(f"{len(x)} {dt}\n" + " ".join(f"{v:.9e}" for v in x) + "\n")


def _triangle(dt, ntau):
    from fk_synthetics.hpulse96 import _pultd
    x, _ = _pultd(np.float32(ntau) * np.float32(dt), np.float32(dt), 512)
    return x[:int(np.max(np.nonzero(x))) + 1]


@pytest.mark.parametrize("dozero", [False, True])
def test_user_pulse_equals_triangular(grn_crust, tmp_path, dozero):
    from fk_synthetics.hpulse96 import HPulse96
    dt = grn_crust["dt"]
    _write_pulse(tmp_path / "p.txt", _triangle(dt, 3), dt)
    a = HPulse96(pulse_type="triangular", ntau=3, idva=1, dozero=dozero).run(grn_crust)
    b = HPulse96(pulse_type="user", rfile=str(tmp_path / "p.txt"), idva=1,
                 dozero=dozero).run(grn_crust)
    for ta, tb in zip(a, b):
        np.testing.assert_allclose(tb.data, ta.data, atol=1e-6 * np.abs(ta.data).max())


def test_user_pulse_other_dt_is_resampled(grn_crust, tmp_path):
    """Triangle written at dt/2 must reproduce the triangle at dt."""
    from fk_synthetics.hpulse96 import HPulse96
    dt = grn_crust["dt"]
    tri = _triangle(dt, 3)
    t = np.arange(len(tri)) * dt
    fine = np.interp(np.arange(2 * (len(tri) - 1) + 1) * dt / 2, t, tri)
    _write_pulse(tmp_path / "fine.txt", fine, dt / 2)
    a = HPulse96(pulse_type="triangular", ntau=3, idva=1).run(grn_crust)
    with pytest.warns(UserWarning, match="resampled"):
        b = HPulse96(pulse_type="user", rfile=str(tmp_path / "fine.txt"), idva=1).run(grn_crust)
    for ta, tb in zip(a, b):
        np.testing.assert_allclose(tb.data, ta.data, atol=1e-4 * np.abs(ta.data).max())


@pytest.mark.parametrize("content", ["10 0.25\n0 1 2 3\n", "abc\n", ""])
def test_user_pulse_bad_file(grn_crust, tmp_path, content):
    from fk_synthetics.hpulse96 import HPulse96
    (tmp_path / "bad.txt").write_text(content)
    with pytest.raises(ValueError, match="User pulse file"):
        HPulse96(pulse_type="user", rfile=str(tmp_path / "bad.txt")).run(grn_crust)
