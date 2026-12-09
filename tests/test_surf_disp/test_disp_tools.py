"""Tests for surf_disp.disp_tools and the `surfquake surfdisp` command."""
import sys

import numpy as np
import pytest

from surfquakecore.surf_disp.disp_tools import (
    read_model96, make_periods, dispersion_table, write_dispersion_csv)
from surfquakecore.surf_disp.surf96 import Surf96Solver

MODEL96 = """MODEL.01
test ocean model
ISOTROPIC
KGS
{earth}
1-D
CONSTANT VELOCITY
LINE08
LINE09
LINE10
LINE11
      H(KM)   VP(KM/S)   VS(KM/S) RHO(GM/CC)     QP         QS       ETAP       ETAS      FREFP      FREFS
     2.0000     1.5000     0.0000     1.0200  0.0 0.0 0.00 0.00 1.00 1.00
     1.0000     2.0000     1.1000     2.3000  0.0 0.0 0.00 0.00 1.00 1.00
     6.0000     6.2000     3.5000     2.8000  0.0 0.0 0.00 0.00 1.00 1.00
    20.0000     8.0000     4.5000     3.3000  0.0 0.0 0.00 0.00 1.00 1.00
     0.0000     8.2000     4.7000     3.4000  0.0 0.0 0.00 0.00 1.00 1.00
"""


@pytest.fixture
def model_file(tmp_path):
    p = tmp_path / "ocean.d"
    p.write_text(MODEL96.format(earth="FLAT EARTH"))
    return p


def test_read_model96(model_file, tmp_path):
    m, iflsph, title = read_model96(model_file)
    assert (m.nlayer, iflsph, title) == (5, 0, "test ocean model")
    np.testing.assert_allclose(m.h, [2.0, 1.0, 6.0, 20.0])
    assert m.vs[0] == 0.0 and m.vp[-1] == 8.2
    sph = tmp_path / "sph.d"
    sph.write_text(MODEL96.format(earth="SPHERICAL EARTH"))
    assert read_model96(sph)[1] == 1


def test_read_model96_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_model96(tmp_path / "missing.d")
    bad = tmp_path / "bad.csv"
    bad.write_text("period,phase\n1,2\n")
    with pytest.raises(ValueError, match="model96"):
        read_model96(bad)


def test_make_periods(tmp_path):
    np.testing.assert_allclose(make_periods(1, 100, 3), [1, 10, 100])
    np.testing.assert_allclose(make_periods(2, 10, 5, "lin"), [2, 4, 6, 8, 10])
    np.testing.assert_allclose(make_periods(periods="20, 1,5"), [1, 5, 20])
    f = tmp_path / "p.csv"
    f.write_text("period,phase_velocity_rayleigh\n1.0,3\n2.5,3\n10,3\n")
    np.testing.assert_allclose(make_periods(periods=str(f)), [1, 2.5, 10])
    with pytest.raises(ValueError):
        make_periods(10, 5, 4)


def test_table_columns_and_values(model_file, tmp_path):
    m, iflsph, _ = read_model96(model_file)
    per = make_periods(2, 40, 8)
    tab = dispersion_table(m, per, nmodes=2, iflsph=iflsph)
    assert list(tab) == ["period",
                         "phase_velocity_rayleigh", "phase_velocity_love",
                         "phase_velocity_rayleigh_mode1", "phase_velocity_love_mode1",
                         "group_velocity_rayleigh", "group_velocity_love",
                         "group_velocity_rayleigh_mode1", "group_velocity_love_mode1"]
    ref = Surf96Solver(m, iflsph).dispersion(per, "love", 2, return_group=True)
    np.testing.assert_array_equal(tab["phase_velocity_love"], ref["phase"][0])
    np.testing.assert_array_equal(tab["group_velocity_love_mode1"], ref["group"][1])

    out = write_dispersion_csv(tab, tmp_path / "d.csv")
    lines = out.read_text().splitlines()
    assert lines[0].split(",") == list(tab)
    assert len(lines) == per.size + 1


def test_cli_surfdisp(model_file, monkeypatch, capsys):
    from surfquakecore.cli.main import main
    out = model_file.with_name("ocean_dispersion.csv")
    monkeypatch.setattr(sys, "argv", ["surfquake", "surfdisp", "-M", str(model_file),
                                      "-p", "2,5,10,20", "--plot"])
    with pytest.raises(SystemExit) as exc:          # main() exits 0 after a command
        main()
    assert exc.value.code == 0
    assert out.is_file() and out.with_suffix(".pdf").is_file()
    header = out.read_text().splitlines()[0]
    assert header == ("period,phase_velocity_rayleigh,phase_velocity_love,"
                      "group_velocity_rayleigh,group_velocity_love")
    assert "Written:" in capsys.readouterr().out
