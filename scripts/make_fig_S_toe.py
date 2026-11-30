import os
# Supplementary figure: time of emergence (from Table_V2_city_ToE.csv of the notebook)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import BoundaryNorm, ListedColormap
import cartopy.crs as ccrs, cartopy.feature as cfeature
NB  = os.path.join(os.environ.get('DATA_DIR', '.'), '')
OUT = os.path.join(os.environ.get('FIG_DIR', 'figures'), '')+'Fig_S_time_of_emergence_K11'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
toe = pd.read_csv(NB + 'Table_V2_city_ToE.csv'); allc = pd.read_csv(NB + 'Table_S_city_sensitivity_K11.csv')
assert len(toe) == len(allc) == 6164 and (toe['city'].values == allc['city'].values).all()
val = toe['valid'].astype(bool).to_numpy(); lat = allc['lat'].to_numpy(); lng = allc['lng'].to_numpy()
VARS = [('tmax', 'Maximum temperature'), ('tmin', 'Minimum temperature'), ('precip', 'Precipitation'), ('dew', 'Dewpoint temperature')]
bounds = np.arange(1983, 2024, 4); cmap = plt.get_cmap('viridis_r', len(bounds) - 1); norm = BoundaryNorm(bounds, cmap.N)
fig = plt.figure(figsize=(7.4, 7.6))
gm = gridspec.GridSpec(2, 2, figure=fig, top=0.97, bottom=0.50, left=0.04, right=0.98, hspace=0.30, wspace=0.05)
pos = {'tmax': gm[0, 0], 'tmin': gm[0, 1], 'precip': gm[1, 0], 'dew': gm[1, 1]}
short = {'tmax': 'Tmax', 'tmin': 'Tmin', 'precip': 'Precipitation', 'dew': 'Dewpoint'}
letters = dict(zip([v for v, _ in VARS], 'abcd'))
for v, name in VARS:
    ax = fig.add_subplot(pos[v], projection=ccrs.PlateCarree()); ax.set_extent([-170, 180, -58, 78], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='#f4f4f2', zorder=0); ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='0.5', zorder=1)
    for sp in ax.spines.values(): sp.set_visible(True)
    t = toe['ToE_2_' + v].to_numpy(); em = val & np.isfinite(t)
    ax.scatter(lng[val & ~em], lat[val & ~em], s=1.2, c='#c8ccd0', lw=0, zorder=2, transform=ccrs.PlateCarree())
    sc = ax.scatter(lng[em], lat[em], s=2.2, c=t[em], cmap=cmap, norm=norm, lw=0, zorder=3, transform=ccrs.PlateCarree())
    ax.set_title('(%s) %s: %.0f%% by 2019' % (letters[v], short[v], 100 * em.sum() / val.sum()), loc='left', fontsize=10)
cax = fig.add_axes([0.30, 0.435, 0.40, 0.016])
cb = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=bounds[::2]); cb.set_label('Time of emergence (center year of the nine-year window)', fontsize=9); cb.ax.xaxis.set_label_position('top'); cb.ax.tick_params(labelsize=8.5)
gc = gridspec.GridSpec(1, 1, figure=fig, top=0.345, bottom=0.07, left=0.10, right=0.98)
ax = fig.add_subplot(gc[0, 0]); years = np.arange(1983, 2020)
colors = {'tmin': '#C1121F', 'tmax': '#F46036', 'precip': '#1b7837', 'dew': '#2E86AB'}
for v, name in VARS:
    t = toe['ToE_2_' + v].to_numpy()[val]; cum = [100 * np.mean(np.isfinite(t) & (t <= y)) for y in years]
    ax.plot(years, cum, color=colors[v], lw=1.8, label=name)
ax.axvspan(1979, 1999, color='#f3e8c8', alpha=0.5, lw=0, zorder=0)
ax.set_xlim(1981.5, 2020.5); ax.set_ylim(0, 100); ax.set_xlabel('Center year of the nine-year window'); ax.set_ylabel('Cities whose nine-year mean\nhas emerged (%)')
ax.set_title('(e) Cumulative share of cities that have emerged', loc='left'); ax.legend(loc='upper left', frameon=False); ax.grid(axis='y', color='0.9', lw=0.6)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight', dpi=170); print('saved', OUT)
