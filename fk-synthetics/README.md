# fk-synthetics

Optional SurfQuake add-on: frequency–wavenumber synthetic seismograms in 1-D
layered media with the programs of *Computer Programs in Seismology*
(R. B. Herrmann, Saint Louis University).

| step     | implementation |
|----------|----------------|
| hprep96  | Python (`hprep96.py`) |
| hspec96  | original Fortran compiled with `numpy.f2py` → `fk_synthetics._hspec96` |
| hpulse96 | Python (`hpulse96.py`, incl. the `hspec96.grn` reader) |
| fmech96  | Python (`synthetic.py`) |

## Install

The Fortran kernel needs a Fortran compiler
(Linux `apt install gfortran`, macOS `brew install gcc`,
conda `conda install -c conda-forge gfortran`).

```bash
pip install ./fk-synthetics          # from the SurfQuakeCore repository
# once published on PyPI:  pip install surfquake[synth]
```

If compilation fails the package **still installs** with a warning; then
`fk_synthetics.HAS_HSPEC96` is `False` and `HSpec96.run_hspec()` raises a clear
error. Build switches: `FK_SYNTHETICS_NO_FORTRAN=1`,
`FK_SYNTHETICS_REQUIRE_FORTRAN=1`, `FC=...`, `FFLAGS=...` (default
`-O2 -std=legacy`).

## Use

```python
from fk_synthetics.runner import HSpec96, DistanceSpec, SourceDepths
from fk_synthetics.hpulse96 import HPulse96, read_hspec96_grn
from fk_synthetics.synthetic import GreensToSeismogram

hs = HSpec96(workdir="./run")
hs.prepare("model.d", [DistanceSpec(50.0, 0.25, 512), DistanceSpec(100.0, 0.25, 512)],
           src_depth=[SourceDepths(5.0, 15.0, 5.0)])
grn = hs.run_hspec()                       # -> run/hspec96.grn
gf = HPulse96(pulse_type="triangular", ntau=4, idva=0).run(read_hspec96_grn(grn))
syn = GreensToSeismogram().synthesize(gf, strike_deg=30, dip_deg=60, rake_deg=90,
                                      Mw=4.5, azimuth_deg=45, output="ZRT")
```

Command line, from SurfQuake (Section 8 of `surfquake -h`):

```bash
surfquake hspec96 -M ./run/model.d -d ./run/distances.txt -HS 10 -HR 0 --out ./run
surfquake hpulse96 -t -l 4 -D --grn ./run/hspec96.grn --out ./run/greens
surfquake synthetics -DC -S 30 -D 60 -R 90 -MW 4.5 -A 45 -ROT --grn "./run/greens/*.h5" --out ./run/syn
```

The same commands exist stand-alone as `fk hspec96py`, `fk hpulse96py` and
`fk synthetics` (`<command> -h` for all options).

### Notes

* `run_hspec(isolated=True)` (default) runs the Fortran in a child Python
  process: hspec96 calls `STOP` on bad input, which would otherwise end the
  calling interpreter (a SurfQuake session) without a Python exception.
  Failures raise `HSpec96Error` with hspec96's output. `isolated=False` runs
  it in-process.
* hspec96 re-reads the model by the name stored in `hspec96.dat`
  (`character*80`), so `prepare()` and `fk hspec96py` copy the model into the
  work folder as `model96.d`.
* Fluid (water) layers are supported (acoustic limit in `hprep96.gttdtdp`).

## Fortran sources

`fortran/hspec96_mod.f` is CPS `hspec96.f` with `program hspec96` →
`subroutine hspec96_main()`; `igetmod.f`, `mchdep.f` come from CPS;
`argv_env_compat.f` takes command-line flags from the `CPS_ARGV`
environment variable; `hspec96.pyf` is the f2py signature.

## Tests

```bash
pip install pytest
pytest -q tests
```
