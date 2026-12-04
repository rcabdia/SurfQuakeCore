<p align="center">
  <img src="https://raw.githubusercontent.com/rcabdia/SurfQuakeCore/main/surfquakecore/resources/logo/surfQuake.png" width="520" alt="surfQuake">
</p>

<p align="center">
  <b>From continuous waveforms to earthquake catalogs, source parameters and focal mechanisms — in Python.</b>
</p>

<p align="center">
  <a href="https://github.com/rcabdia/SurfQuakeCore/actions/workflows/python-app.yml"><img src="https://github.com/rcabdia/SurfQuakeCore/actions/workflows/python-app.yml/badge.svg" alt="Python application"></a>
  <a href="https://pypi.org/project/surfquake/"><img src="https://img.shields.io/pypi/v/surfquake?color=1f4e9c" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-1f4e9c" alt="Python 3.9+">
  <a href="https://www.gnu.org/licenses/gpl-3.0"><img src="https://img.shields.io/badge/license-GPLv3-1f4e9c" alt="License: GPL v3"></a>
  <a href="https://projectisp.github.io/surfquaketutorial.github.io/"><img src="https://img.shields.io/badge/docs-tutorial%20book-c0392b" alt="Documentation"></a>
  <a href="https://doi.org/10.1785/0220240186"><img src="https://img.shields.io/badge/DOI-10.1785%2F0220240186-555" alt="DOI"></a>
</p>

---

**SurfQuake Core** automates the full workflow for estimating seismic source parameters.
- **Command line**: `surfquake <command>`, driven by small `.ini` config files.
- **Python library**: `import surfquakecore` into your own scripts.
- **Graphical interface**: through [ISP (Integrated Seismic Program)](https://github.com/ProjectISP/ISP), which installs SurfQuake Core automatically.

## The workflow

```
 waveforms ─► project ─► pick / ccpick / trigg ─► associate ─► locate ─┬─► source   (Mw, Mo, fc, stress drop…)
                                                                       ├─► polarity ─► focmec  (first motion)
                                                                       └─► mti      (moment tensor)
                                                                                 │
                                  plotmap ◄── buildcatalog (QuakeML) ◄───────────┘ ──► cat_stats
```

Each step reads the output of the previous one, so you can run the whole chain or start anywhere with your own picks, locations or catalogs.

## Highlights

- **Waveform tools**: Interactive signal processing and plotting, spectra, spectrograms, CWT, beamforming, PPSD noise databases, ambient noise cross-correlation and stacking, FTAN dispersion, and Rayleigh-wave ellipticity (DOP-E).
- **Picking**: PhaseNet deep-learning picker, a cross-correlation (template matching) picker with PhaseNet-compatible output, and STA/LTA or kurtosis triggers for continuous data.
- **Association and location**: Characteristic Funtions for coincidence trigger, REAL associator and NonLinLoc, with your own velocity models.
- **Source parameters**: Spectral inversion of P and S waves (SourceSpec-based), with local magnitude.
- **Focal mechanisms**: Automatic first-motion polarities, FOCMEC, and Bayesian moment tensor inversion (ISOLA).
- **Catalog**: one self-contained QuakeML file joining locations, magnitudes, moment tensors and first-polarity mechanisms, plus a readable text catalog and a log of every match.

## Install

```bash
pip install surfquake # python version range [3.9 - 3.11]
```

Check the installation:

```bash
surfquake -h      # list all commands
surfquake play    # ...and something more relaxing
```

SurfQuake Core is also installed automatically with [ISP](https://github.com/ProjectISP/ISP).

## Quick start

Every command documents itself with `-h`, and `make_config` writes commented templates for the ones that need a configuration file:

```bash
surfquake make_config -h # list the available templates
surfquake make_config -c typical_config -o ./configs  # e.g. the trace processing
surfquake quick -w "./file.mseed" -c "./typical_config.yaml" # process and plot
```

The [Tutorial Book](https://projectisp.github.io/surfquaketutorial.github.io/) walks through the full workflow with real data.

## Commands

| Section | Commands |
|---|---|
| **Project, metadata, catalog** | `project` · `make_config` · `config` · `csv2xml` · `buildcatalog` · `buildmticonfig` · `plotmap` · `cat_stats` |
| **Waveform processing and inspection** | `quick` · `info` · `explore` · `processing` · `processing_daily` |
| **Detection, picking, association** | `pick` · `ccpick` · `associate` · `trigg` |
| **Location, source, mechanism** | `locate` · `source` · `polarity` · `focmec` · `plotmec` · `mti` |
| **Time-frequency and array plotting** | `specplot` · `beamplot` |
| **PPSD and ambient noise** | `ppsdDB` · `ppsdPlot` · `ant_create_dict` · `ant_process_matrix` · `ant_cross_stack` · `cwt_aftan` · `ellipticity` · `ellipplot` |

Run `surfquake <command> -h` for the options and examples of each one.

## Documentation

Installation notes, tutorials and examples for the command line, the library and the GUI:
**https://projectisp.github.io/surfquaketutorial.github.io/**

## Citation

If SurfQuake helps your research, please cite:

> Cabieces, R., Junqueira, T. C., Harris, K., Relinque, J., Satriano, C., & Vackář, J. (2025). surfQuake: A new Python toolbox for the workflow process of seismic sources. *Seismological Research Letters*, 96(5), 3231–3243. https://doi.org/10.1785/0220240186

```bibtex
@article{cabieces2025surfquake,
  title   = {surfQuake: A new Python toolbox for the workflow process of seismic sources},
  author  = {Cabieces, Roberto and Junqueira, Thiago C. and Harris, Katrina and
             Relinque, Jes{\'u}s and Satriano, Claudio and Vack{\'a}{\v{r}}, Ji{\v{r}}{\'i}},
  journal = {Seismological Research Letters},
  volume  = {96},
  number  = {5},
  pages   = {3231--3243},
  year    = {2025},
  doi     = {10.1785/0220240186}
}
```

and, for the graphical interface, ISP:

> Cabieces, R., Olivar-Castaño, A., Junqueira, T. C., Relinque, J., Fernandez-Prieto, L., Vackář, J., Rösler, B., Barco, J., Pazos, A., & García-Martínez, L. (2022). Integrated Seismic Program (ISP): A new Python GUI-based software for earthquake seismology and seismic signal processing. *Seismological Research Letters*, 93(3), 1895–1908. https://doi.org/10.1785/0220210205

## Built on

SurfQuake stands on the shoulders of great open-source seismology software:
[ObsPy](https://www.obspy.org), PhaseNet, REAL, NonLinLoc, SourceSpec, FOCMEC and Bayesian ISOLA.
Please also cite the methods you use.

## License

SurfQuake Core is free software released under the [GNU General Public License v3](https://www.gnu.org/licenses/gpl-3.0).
