# -*- coding: utf-8 -*-
# ------------------------------------------------------------------
# Filename: _report_pdf.py
# Program: surfQuake
# Date: December 2026
# Purpose: one PDF report of a moment tensor inversion (summary, station map, waveform fit)
# Author: Roberto Cabieces
#  Email: rcabdia@roa.es
# --------------------------------------------------------------------

"""
PDF report of a Bayesian ISOLA moment tensor inversion, as a method of
:class:`~surfquakecore.moment_tensor.sq_isola_tools.bayes_isola.plot.plot`.

Page 1 (A4 portrait):

* header: event and solution at a glance
* summary of the main results (hypocentre, centroid, moment, mechanism, quality) with the beachball
* map of the stations (GEBCO by default, see :func:`plot_stations`)
* fit of the waveforms, as many stations as fit on the page

The waveforms of the remaining stations continue on the next pages; the last page (landscape) is the record
section of the processed data (``stream_raw.png``), when the inversion saved it.
"""

import os
import tempfile

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from obspy.imaging.beachball import beach

from surfquakecore.moment_tensor.sq_isola_tools.bayes_isola.MT_comps import a2mt, decompose

A4 = (8.27, 11.69)  # inches, portrait
_MARGIN = 0.05  # figure fraction, left / right
_WAVE_PAGE_STATIONS = 10  # stations per waveform page after the first one


def report_pdf(self, outfile='$outdir/report_$id.pdf', basemap='gebco', network=True, event_id=None):
	"""
	Write a PDF report of the inversion: summary of the results and beachball, station map and waveform fit.

	:param outfile: path of the PDF file; ``$outdir`` is the output folder of the event and ``$id`` its event id
	:type outfile: string, optional
	:param basemap: ``'gebco'`` (default) or ``'simple'``; if GEBCO fails, the report is written again with
		the simple basemap
	:type basemap: string, optional
	:param network: include the network code in the station labels of the map
	:type network: bool, optional
	:param event_id: event id in the file name and the header; default: the origin time as dd_mm_YYYY_HHMMSS,
		the same id that names the event's output folder
	:type event_id: string, optional
	:return: path of the PDF file
	"""
	if event_id is None:
		event_id = self.inp.event['t'].strftime('%d_%m_%Y_%H%M%S')
	outfile = outfile.replace('$outdir', self.outdir).replace('$id', event_id)
	with plt.rc_context({'font.size': 9}):
		try:
			_write_report(self, outfile, basemap, network, event_id)
		except Exception as error:
			if basemap != 'gebco':
				raise
			print(f"GEBCO failed while writing the PDF report ({type(error).__name__}: {error}); "
				  f"simple basemap instead")
			plt.close('all')
			_write_report(self, outfile, 'simple', network, event_id)
	self.plots['report'] = outfile
	return outfile


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def _write_report(self, outfile, basemap, network, event_id):
	from surfquakecore.moment_tensor.sq_isola_tools.bayes_isola._plot import _station_map

	C = self.MT._centroid
	decomp = self.MT.mt_decomp or decompose(a2mt(C['a']))
	stations = list(range(self.inp.nr))

	with tempfile.TemporaryDirectory() as tmp, PdfPages(outfile) as pdf:
		fig = plt.figure(figsize=A4)
		_header(self, fig, C, decomp, event_id)
		_summary(self, fig, C, decomp, rect=[_MARGIN, 0.665, 0.64, 0.255])
		_beachball(fig, C, decomp, rect=[0.70, 0.675, 0.25, 0.235])
		_station_map(self, basemap, network, False, False, 7, fig=fig, rect=[_MARGIN + 0.04, 0.37, 0.82, 0.265],
					 title=False)
		fig.text(_MARGIN, 0.645, 'Stations', fontsize=11, fontweight='bold')

		# waveforms: as many stations as fit below the map, the rest on the next pages
		fig.text(_MARGIN, 0.295, 'Waveform fit', fontsize=11, fontweight='bold')
		rect = [_MARGIN, 0.015, 1 - 2 * _MARGIN, 0.27]
		first, image = _waveforms_that_fit(self, stations, rect, tmp)
		if first:
			_show_image(fig, image, rect)
		pdf.savefig(fig)
		plt.close(fig)

		rest = stations[len(first):]
		for page, i in enumerate(range(0, len(rest), _WAVE_PAGE_STATIONS)):
			chunk = rest[i:i + _WAVE_PAGE_STATIONS]
			fig = plt.figure(figsize=A4)
			fig.text(_MARGIN, 0.965, f'Waveform fit (continued, {page + 2})', fontsize=11, fontweight='bold')
			fig.text(1 - _MARGIN, 0.965, f'Event ID {event_id}', fontsize=9, color='0.35', ha='right')
			_show_image(fig, _render_waveforms(self, chunk, tmp), [_MARGIN, 0.03, 1 - 2 * _MARGIN, 0.92])
			pdf.savefig(fig)
			plt.close(fig)

		# last page, landscape: record section of the processed data, saved by the waveform processing
		section = os.path.join(self.outdir, 'stream_raw.png')
		if os.path.isfile(section):
			fig = plt.figure(figsize=(A4[1], A4[0]))
			fig.text(_MARGIN, 0.945, 'Data (record section)', fontsize=11, fontweight='bold')
			fig.text(1 - _MARGIN, 0.945, f'Event ID {event_id}', fontsize=9, color='0.35', ha='right')
			_show_image(fig, plt.imread(section), [_MARGIN, 0.03, 1 - 2 * _MARGIN, 0.89], anchor='C')
			pdf.savefig(fig)
			plt.close(fig)

		info = pdf.infodict()
		info['Title'] = f'surfQuake moment tensor inversion, event {event_id}'
		info['Subject'] = event_id
		info['Creator'] = 'surfQuake'


def _header(self, fig, C, decomp, event_id):
	ev = self.inp.event
	t = (ev['t'] + C['shift']).strftime('%Y-%m-%d %H:%M:%S')
	fig.text(_MARGIN, 0.965, 'surfQuake · Moment tensor inversion', fontsize=15, fontweight='bold')
	fig.text(1 - _MARGIN, 0.965, f'Event ID {event_id}', fontsize=10, color='0.25', ha='right', fontweight='bold')
	fig.text(_MARGIN, 0.943, f"{t} UTC    Mw {decomp['Mw']:.1f}    "
							 f"{abs(C['lat']):.3f}°{'N' if C['lat'] >= 0 else 'S'}  "
							 f"{abs(C['lon']):.3f}°{'E' if C['lon'] >= 0 else 'W'}    depth {C['z'] / 1e3:.1f} km",
			 fontsize=10, color='0.25')
	fig.add_artist(plt.Line2D([_MARGIN, 1 - _MARGIN], [0.932, 0.932], color='0.6', linewidth=0.8))


def _summary(self, fig, C, decomp, rect):
	"""Main results as two columns of labelled blocks."""
	ev = self.inp.event
	used = [s for s in self.inp.stations if s.get('useZ') or s.get('useN') or s.get('useE')]
	n_comps = sum(bool(s.get(k)) for s in self.inp.stations for k in ('useZ', 'useN', 'useE'))
	fmin = min(s['fmin'] for s in used) if used else np.nan
	fmax = max(s['fmax'] for s in used) if used else np.nan
	shift = C['shift']
	dx, dy = C['x'] / 1e3, C['y'] / 1e3  # km north, km east of the epicentre
	dz = (C['z'] - ev['depth']) / 1e3

	left = [
		('Hypocenter', [
			('Origin time', ev['t'].strftime('%Y-%m-%d %H:%M:%S')),
			('Lat / Lon', f"{float(ev['lat']):.3f}° / {float(ev['lon']):.3f}°"),
			('Depth', f"{ev['depth'] / 1e3:.1f} km"),
			('Magnitude', f"{ev['mag']:.1f}" + (f"  ({ev['agency']})" if ev.get('agency') else '')),
		]),
		('Centroid', [
			('Time shift', f"{shift:+.2f} s"),
			('Lat / Lon', f"{C['lat']:.3f}° / {C['lon']:.3f}°"),
			('Offset', f"{abs(dx):.1f} km {'N' if dx >= 0 else 'S'}, {abs(dy):.1f} km {'E' if dy >= 0 else 'W'}"),
			('Depth', f"{C['z'] / 1e3:.1f} km  ({dz:+.1f} km)"),
		]),
	]
	right = [
		('Source', [
			('M0', f"{decomp['mom']:.2e} Nm"),
			('Mw', f"{decomp['Mw']:.2f}"),
			('DC / CLVD / ISO', ' / '.join(f"{_pct(decomp[k]):.0f}" for k in ('dc_perc', 'clvd_perc', 'iso_perc'))
			 + ' %'),
			('Plane 1 (s/d/r)', f"{decomp['s1']:.0f}° / {decomp['d1']:.0f}° / {decomp['r1']:.0f}°"),
			('Plane 2 (s/d/r)', f"{decomp['s2']:.0f}° / {decomp['d2']:.0f}° / {decomp['r2']:.0f}°"),
		]),
		('Quality', [
			('Variance reduction', f"{C['VR'] * 100:.0f} %"),
			('Condition number', f"{C['CN']:.1f}"),
			('Stations / comps', f"{len(used)} / {n_comps}"),
			('Frequency band', f"{fmin:.3f} – {fmax:.3f} Hz"),
			('Inversion', ('deviatoric' if self.MT.deviatoric else 'full') + ' MT'),
			('Data covariance', ('noise + cross-comp.' if self.cova.LT3 else 'noise, no cross-comp.')
			 if self.cova.Cd_inv else 'none'),
		]),
	]
	x0, y0, w, h = rect
	line = 0.0148  # figure fraction per line
	value_offset = (0.115, 0.14)  # figure fraction from the label to the value, per column
	for col, blocks in enumerate((left, right)):
		x = x0 + col * w / 2
		y = y0 + h
		for title, rows in blocks:
			fig.text(x, y, title, fontsize=10, fontweight='bold', va='top', color='#1f4e9c')
			y -= line * 1.25
			for key, value in rows:
				fig.text(x, y, key, fontsize=8, va='top', color='0.35')
				fig.text(x + value_offset[col], y, value, fontsize=8, va='top')
				y -= line
			y -= line * 0.6

	warnings = []
	if C.get('edge'):
		warnings.append('centroid on the edge of the spatial grid')
	if shift in (self.data.shifts[0], self.data.shifts[-1]):
		warnings.append('centroid on the edge of the time grid')
	if warnings:
		fig.text(x0, y0 + 0.012, 'Warning: ' + '; '.join(warnings), fontsize=8, color='#c0392b', va='top')


def _beachball(fig, C, decomp, rect):
	ax = fig.add_axes(rect)
	ax.set_aspect('equal')
	ax.axis('off')
	ax.set_xlim(-105, 105)
	ax.set_ylim(-105, 105)
	ax.add_collection(beach(a2mt(C['a'], system='USE'), xy=(0, 0), width=200, linewidth=1.2, facecolor='#1f4e9c',
							edgecolor='black', zorder=1))
	ax.add_collection(beach((decomp['s1'], decomp['d1'], decomp['r1']), xy=(0, 0), width=200, nofill=True,
							linewidth=0.6, edgecolor='0.2', zorder=2))
	ax.set_title('Best solution (full MT, DC lines)', fontsize=8, color='0.35')


def _pct(value):
	"""Percentage for display, without a '-0' for tiny negative numerical noise."""
	return 0.0 if abs(value) < 0.5 else value


def _render_waveforms(self, stations, tmp):
	"""Waveform fit of these stations drawn by plot_seismo into a PNG; returns the image array."""
	path = os.path.join(tmp, f"seismo_{stations[0]}_{len(stations)}.png")
	plots = dict(self.plots)  # plot_seismo records its file in self.plots: keep the real ones
	with plt.rc_context({'savefig.dpi': 200}):
		self.plot_seismo(outfile=path, plot_stations=list(stations))
	self.plots.clear()
	self.plots.update(plots)
	return plt.imread(path)


def _waveforms_that_fit(self, stations, rect, tmp, min_scale=0.8):
	"""
	The first stations whose waveform fit fits in rect (figure fraction of an A4 page), with their image.
	The image may be shrunk down to min_scale of the box width to fit one more station.
	"""
	box_w, box_h = rect[2] * A4[0], rect[3] * A4[1]
	for n in range(len(stations), 0, -1):
		image = _render_waveforms(self, stations[:n], tmp)
		height = box_w * image.shape[0] / image.shape[1]
		if height * min_scale <= box_h:
			return stations[:n], image
	return [], None


def _show_image(fig, image, rect, anchor='N'):
	"""Image in the axes box rect, as large as fits, anchored to the top (or to ``anchor``)."""
	ax = fig.add_axes(rect)
	ax.imshow(image, interpolation='lanczos')
	ax.set_anchor(anchor)
	ax.axis('off')
