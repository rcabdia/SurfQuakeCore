from math import sin,cos,radians
import numpy as np
import matplotlib.pyplot as plt

def plot_stations(self, outfile='$outdir/stations.png', network=True, location=False, channelcode=False, fontsize=0,
				  basemap='gebco'):
	"""
	Map of the stations used in the inversion, drawn like the catalog map of ``surfquake plotmap``
	(:mod:`surfquakecore.seismic_plot.plot_map`): GEBCO topography by default, Natural Earth land / sea
	if GEBCO does not answer.

	:param outfile: path to file for plot output; if ``None`` plots to the screen
	:type outfile: string, optional
	:param network: include network code into station label
	:type network: bool, optional
	:param location: include location code into station label
	:type location: bool, optional
	:param channelcode: include channel code into station label
	:type channelcode: bool, optional
	:param fontsize: font size for all texts in the plot; if zero, the size is chosen automatically
	:type fontsize: scalar, optional
	:param basemap: ``'gebco'`` (default) or ``'simple'`` (Natural Earth land / sea)
	:type basemap: string, optional

	The stations are coloured by the components used in the inversion; the epicentre is a star and the
	centroid, when the inversion has one, is drawn as the beachball of the solution.
	"""
	if outfile:
		outfile = outfile.replace('$outdir', self.outdir)
	try:
		fig = _station_map(self, basemap, network, location, channelcode, fontsize)
		if outfile:
			fig.savefig(outfile, dpi=200, bbox_inches='tight')
	except Exception as error:
		if basemap != 'gebco':
			raise
		# GEBCO tiles can fail while rendering (they are fetched at draw time): redraw with the simple map
		print(f"GEBCO failed while drawing the station map ({type(error).__name__}: {error}); simple basemap instead")
		plt.close('all')
		fig = _station_map(self, 'simple', network, location, channelcode, fontsize)
		if outfile:
			fig.savefig(outfile, dpi=200, bbox_inches='tight')
	if outfile:
		self.plots['stations'] = outfile
	else:
		plt.show()
	plt.close(fig)


def _station_map(self, basemap, network, location, channelcode, fontsize, fig=None, rect=None, title=True):
	"""
	Draw the station map of :func:`plot_stations` and return the figure.

	fig, rect: draw into this figure, in the axes box rect = [left, bottom, width, height] (figure fraction),
	instead of a new figure (used by the PDF report); title: put the title above the map.
	"""
	import cartopy.crs as ccrs
	from matplotlib.lines import Line2D
	from matplotlib.transforms import offset_copy
	from obspy.core.event import Catalog
	from obspy.imaging.beachball import beach
	from surfquakecore.seismic_plot.plot_map import MapConfig, SeismicMap
	from surfquakecore.moment_tensor.sq_isola_tools.bayes_isola.MT_comps import a2mt

	fs = fontsize or 9
	ev = self.inp.event
	ev_lon, ev_lat = float(ev['lon']), float(ev['lat'])
	centroid = getattr(self.MT, '_centroid', None)

	# extent: epicentre and stations with a 15 % margin (at least 0.25 degrees)
	lons = [ev_lon] + [float(s['lon']) for s in self.inp.stations]
	lats = [ev_lat] + [float(s['lat']) for s in self.inp.stations]
	margin = max(0.25, 0.15 * max(max(lons) - min(lons), max(lats) - min(lats)))
	extent = [max(min(lons) - margin, -180.), min(max(lons) + margin, 180.),
			  max(min(lats) - margin, -90.), min(max(lats) + margin, 90.)]

	# the catalog map provides the basemap (GEBCO -> Natural Earth -> sea colour) and the gridlines
	sm = SeismicMap(Catalog(), MapConfig(cross_sections=False, basemap=basemap))
	sm.fig = fig if fig is not None else plt.figure(figsize=(10, 9))
	sm.ax = ax = sm.fig.add_axes(rect or [0.08, 0.12, 0.84, 0.80], projection=ccrs.PlateCarree())
	ax.set_extent(extent, crs=ccrs.PlateCarree())
	used_basemap = sm._add_basemap(extent, basemap)
	import matplotlib.ticker as mticker
	gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, linewidth=0.4, color='gray', alpha=0.5, linestyle='--')
	gl.right_labels = False
	gl.top_labels = title  # in the PDF report the heading sits above the map
	gl.xlocator = mticker.MaxNLocator(5)
	gl.ylocator = mticker.MaxNLocator(6)
	gl.xlabel_style = gl.ylabel_style = {'size': fs}
	geo = ccrs.PlateCarree()

	# stations, coloured by the components used
	styles = {'all': ('red', 'all components used'), 'some': ('orange', 'some components used'),
			  'none': ('gray', 'not used')}
	present = set()
	text_transform = offset_copy(geo._as_mpl_transform(ax), fig=sm.fig, units='dots', y=-14)
	for sta in self.inp.stations:
		used = [bool(sta.get(k)) for k in ('useN', 'useE', 'useZ')]
		kind = 'all' if all(used) else ('none' if not any(used) else 'some')
		present.add(kind)
		lon, lat = float(sta['lon']), float(sta['lat'])
		ax.scatter(lon, lat, s=140, marker='^', color=styles[kind][0], edgecolors='black', linewidths=0.6,
				   transform=geo, zorder=9)
		label = (sta['network'] + '.' if network and sta.get('network') else '') + sta['code']
		if location and sta.get('location'):
			label += '.' + sta['location']
		if channelcode:
			label += ' ' + sta['channelcode']
		ax.text(lon, lat, label, ha='center', va='top', fontsize=fs, transform=text_transform, zorder=10,
				clip_on=True, bbox=dict(facecolor='sandybrown', alpha=0.5, boxstyle='round', linewidth=0))

	# epicentre, and the beachball of the solution set aside in free space with an arrow to the epicentre
	ax.scatter(ev_lon, ev_lat, s=120, marker='*', color='yellow', edgecolors='black', linewidths=0.8,
			   transform=geo, zorder=13)
	handles = [Line2D([], [], marker='*', color='yellow', markeredgecolor='black', markersize=10,
					  linestyle='None', label='epicenter')]
	if centroid is not None and 'a' in centroid:
		width = 0.07 * (extent[1] - extent[0])
		stations_xy = [(float(s['lon']), float(s['lat'])) for s in self.inp.stations]
		bx, by = _beachball_position((ev_lon, ev_lat), stations_xy, extent, width)
		ball = beach(a2mt(centroid['a'], system='USE'), xy=(bx, by), width=width,
					 linewidth=0.8, facecolor='#1f4e9c', edgecolor='black', alpha=0.85, zorder=12)
		ax.add_collection(ball)
		# arrow from the edge of the ball to the epicentre (shrinkB keeps the head clear of the star)
		dx, dy = ev_lon - bx, ev_lat - by
		norm = float(np.hypot(dx, dy)) or 1.0
		start = (bx + dx / norm * width / 2, by + dy / norm * width / 2)
		ax.annotate('', xy=(ev_lon, ev_lat), xytext=start, xycoords='data', textcoords='data', zorder=12,
					arrowprops=dict(arrowstyle='-|>', color='black', linewidth=1.0, shrinkA=0, shrinkB=6,
									mutation_scale=10))
		handles.append(Line2D([], [], marker='o', color='#1f4e9c', alpha=0.85, markeredgecolor='black', markersize=10,
							  linestyle='None', label='MT solution'))
	handles += [Line2D([], [], marker='^', color=styles[k][0], markeredgecolor='black', markersize=10,
					   linestyle='None', label=styles[k][1]) for k in ('all', 'some', 'none') if k in present]
	ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=len(handles),
			  fontsize=fs, frameon=True, fancybox=True)
	if title:
		ax.set_title('Stations used in the inversion', fontsize=fs + 3, pad=20)
	try:
		_add_locator_globe(sm.fig, ax, extent)
	except Exception as error:  # the globe is a nicety: never lose the map for it
		print(f"locator globe not drawn ({type(error).__name__}: {error})")
	sm.fig.basemap_used = used_basemap
	return sm.fig


def _add_locator_globe(fig, ax, extent, size_inches=1.35):
	"""
	Small globe centred on the map area with a red outline of the map extent. It goes just right of the map
	(top-aligned) when the figure has room there, otherwise inside the top-right corner of the map.
	The relief image ships with cartopy (works offline); coastlines are added only if Natural Earth is available.
	"""
	import cartopy.crs as ccrs
	import cartopy.feature as cfeature

	ax.apply_aspect()  # final map box after the equal-aspect adjustment
	box = ax.get_position()
	fw, fh = fig.get_size_inches()
	w, h = size_inches / fw, size_inches / fh
	gap = 0.012
	if box.x1 + gap + w <= 0.995:
		rect = [box.x1 + gap, box.y1 - h, w, h]  # beside the map
	else:
		rect = [box.x1 - w - 0.006, box.y1 - h - 0.006 * fw / fh, w, h]  # inside the top-right corner
	lon0, lon1, lat0, lat1 = extent
	globe = fig.add_axes(rect, projection=ccrs.Orthographic((lon0 + lon1) / 2, (lat0 + lat1) / 2))
	globe.set_global()
	globe.stock_img()
	try:
		coast = cfeature.NaturalEarthFeature('physical', 'coastline', '110m', facecolor='none', edgecolor='0.3')
		next(iter(coast.geometries()))  # load now: a failed download must not break the save later
		globe.add_feature(coast, linewidth=0.3)
	except Exception:
		pass
	globe.gridlines(linewidth=0.2, color='white', alpha=0.5)
	# the study area; a tiny area is still drawn as a visible square
	cx, cy = (lon0 + lon1) / 2, (lat0 + lat1) / 2
	half_x, half_y = max((lon1 - lon0) / 2, 2.5), max((lat1 - lat0) / 2, 2.5)
	xs = [cx - half_x, cx + half_x, cx + half_x, cx - half_x, cx - half_x]
	ys = [cy - half_y, cy - half_y, cy + half_y, cy + half_y, cy - half_y]
	globe.plot(xs, ys, color='red', linewidth=1.2, transform=ccrs.Geodetic(), zorder=5)
	globe.spines['geo'].set_linewidth(0.6)
	globe.spines['geo'].set_edgecolor('0.3')
	return globe

def _beachball_position(epicenter, stations, extent, width, n_angles=24):
	"""
	Centre for the beachball near the epicentre (map coordinates): the candidate inside the map that stays
	farthest from the epicentre, the stations and their labels (drawn below each station), preferring short arrows.
	"""
	ex, ey = epicenter
	span = max(extent[1] - extent[0], extent[3] - extent[2])
	label_drop = 0.035 * span  # station labels hang below the triangles
	obstacles = np.array([epicenter] + list(stations) + [(x, y - label_drop) for x, y in stations], float)
	r = width / 2
	best, best_score = (ex, ey + 3 * r), -np.inf
	for distance in (2.6 * r, 3.6 * r, 5.0 * r):
		for angle in np.linspace(0, 2 * np.pi, n_angles, endpoint=False):
			x, y = ex + distance * np.cos(angle), ey + distance * np.sin(angle)
			if not (extent[0] + 1.1 * r < x < extent[1] - 1.1 * r and extent[2] + 1.1 * r < y < extent[3] - 1.1 * r):
				continue
			clearance = np.min(np.hypot(obstacles[:, 0] - x, obstacles[:, 1] - y))
			clearance = min(clearance, np.hypot(ex - x, ey - y))
			score = min(clearance, 2.5 * width) - 0.15 * distance  # enough room counts, then shorter arrows win
			if score > best_score:
				best, best_score = (x, y), score
	return best


def plot_covariance_matrix(self, outfile='$outdir/covariance_matrix.png', normalize=False, cholesky=False, fontsize=60, colorbar=False):
	"""
	Plots figure of the data covariance matrix :math:`C_D`.
	
	:param outfile: path to file for plot output; if ``None`` plots to the screen
	:type outfile: string, optional
	:param normalize: normalize each blok (corresponding to one station) of the :math:`C_D` to the same value
	:type normalize: bool, optional
	:param cholesky: plots Cholesky decomposition of the covariance matrix :math:`L^T` instead of the :math:`C_D`
	:type cholesky: bool, optional
	:param fontsize: font size for all texts in the plot
	:type fontsize: scalar, optional
	:param colorbar: show a legend for the color map
	:type colorbar: bool, optional
	"""
	plt.figure(figsize=(55, 50))
	fig, ax = plt.subplots(1, 1)
	if fontsize:
		plt.rcParams.update({'font.size': fontsize})
	Cd = np.zeros((self.data.components*self.data.npts_slice, self.data.components*self.data.npts_slice))
	if not len(self.cova.Cd):
		raise ValueError('Covariance matrix not set or not saved. Run "covariance_matrix(save_non_inverted=True)" first.')
	i = 0
	if cholesky and self.cova.LT3:
		matrix = self.cova.LT3
	elif cholesky:
		matrix = [item for sublist in self.cova.LT for item in sublist]
	else:
		matrix = self.cova.Cd
	for C in matrix:
		if type(C)==int:
			continue
		if normalize and len(C):
			mx = max(C.max(), abs(C.min()))
			C *= 1./mx
		l = len(C)
		Cd[i:i+l,i:i+l] = C
		i += l
		
	Cd = Cd * 1000000 # from m2 to mm2
	
	values = []
	labels = []
	i = 0
	n = self.data.npts_slice
	for stn in self.inp.stations:
		if cholesky and self.cova.LT3:
			j = stn['useZ'] + stn['useN'] + stn['useE']
			if j:
				values.append(i*n + j*n/2)
				labels.append(stn['code'])
				i += j
		else:
			if stn['useZ']:
				values.append(i*n + n/2)
				labels.append(stn['code']+' '+'Z')
				i += 1
			if stn['useN']:
				values.append(i*n + n/2)
				labels.append(stn['code']+' '+'N')
				i += 1
			if stn['useE']:
				values.append(i*n + n/2)
				labels.append(stn['code']+' '+'E')
				i += 1
	ax = plt.gca()
	ax.invert_yaxis()
	ax.xaxis.tick_top()
	mx = max(Cd.max(), abs(Cd.min()))
	cax = plt.matshow(Cd, fignum=1, cmap=plt.get_cmap('seismic'), vmin=-mx, vmax=mx)
	#cb = plt.colorbar(shift, shrink=0.6, extend='both', label='shift [s]')

	if colorbar:
		#cbar = plt.colorbar(cax, shrink=0.6, label='correlation [$\mathrm{m}^2\,\mathrm{s}^{-2}$]')
		cbar = plt.colorbar(cax, shrink=0.6, label='correlation [$\mathrm{mm}^2$]') # TODO

		#cbar = plt.colorbar(cax, ticks=[-mx, 0, mx])

	plt.xticks(values, labels, rotation='vertical')
	plt.yticks(values, labels)
	# Turn off all the ticks
	for t in ax.xaxis.get_major_ticks():
		t.tick1On = False
		t.tick2On = False
	for t in ax.yaxis.get_major_ticks():
		t.tick1On = False
		t.tick2On = False
	
	if outfile:
		outfile = outfile.replace('$outdir', self.outdir)
		plt.savefig(outfile, bbox_inches='tight')
		self.plots['covariance_matrix'] = outfile
	else:
		plt.show()
	plt.clf()
	plt.close('all')
