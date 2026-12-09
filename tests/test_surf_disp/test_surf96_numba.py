"""
surf96: the Numba kernel must reproduce the pure-Python reference.

Phase velocities agree to rounding.  Group velocities are a finite
difference over +-hfrac in period of roots converged to 1e-6 (relative),
so they can differ by up to ~1e-3 km/s when the two backends take a
different refinement path inside that tolerance; the reference itself
moves by the same amount when hfrac changes by 2 %.
"""
import numpy as np
import pytest

pytest.importorskip("numba")

from surfquakecore.surf_disp.surf96 import LayeredModel, Surf96Solver

PERIODS = np.geomspace(1.0, 60.0, 15)

MODELS = {
    "water_top": LayeredModel([2.0, 10.0, 20.0, 30.0], [1.5, 5.8, 6.5, 7.2, 8.0],
                              [0.0, 3.2, 3.7, 4.0, 4.5], [1.0, 2.7, 2.9, 3.1, 3.3]),
    "crust": LayeredModel([5.0, 15.0, 20.0], [5.0, 6.1, 6.7, 8.15],
                          [2.89, 3.52, 3.87, 4.7], [2.5, 2.73, 2.98, 3.36]),
    "lvz": LayeredModel([3.0, 10.0, 15.0, 40.0], [5.5, 6.3, 5.6, 7.9, 8.2],
                        [3.2, 3.6, 3.1, 4.4, 4.7], [2.6, 2.8, 2.7, 3.3, 3.4]),
}


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("wave", ["rayleigh", "love"])
@pytest.mark.parametrize("iflsph", [0, 1])
def test_numba_matches_python(name, wave, iflsph):
    m = MODELS[name]
    ref = Surf96Solver(m, iflsph, backend="python").dispersion(PERIODS, wave, 2, return_group=True)
    out = Surf96Solver(m, iflsph, backend="numba").dispersion(PERIODS, wave, 2, return_group=True)
    for key in ("phase", "group"):
        assert np.array_equal(np.isnan(ref[key]), np.isnan(out[key])), key
    np.testing.assert_allclose(out["phase"], ref["phase"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(out["group"], ref["group"], rtol=0, atol=2e-3)
    assert out["state"]["failed_from_index"] == ref["state"]["failed_from_index"]
    assert out["state"]["last_success_index"] == ref["state"]["last_success_index"]


def test_backend_selection():
    m = MODELS["crust"]
    assert Surf96Solver(m).backend == "numba"            # auto
    assert Surf96Solver(m, backend="python").backend == "python"
    with pytest.raises(ValueError):
        Surf96Solver(m, backend="fortran")
    out = Surf96Solver(m).dispersion(PERIODS, "rayleigh", 1)
    assert out["group"] is None and out["state"]["backend"] == "numba"
    assert np.all(np.isfinite(out["phase"][0]))
