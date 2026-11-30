import os
# Supplementary figure: natural variability and persistence of regime changes (from the Table_V*.csv files of the notebook)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
NB  = os.path.join(os.environ.get('DATA_DIR', '.'), '')
OUT = os.path.join(os.environ.get('FIG_DIR', 'figures'), '')+'Fig_S_variability_persistence_K11'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
nf = pd.read_csv(NB + 'Table_V1_noise_floor.csv'); cbd = pd.read_csv(NB + 'Table_V3_class_by_driver.csv')
rr = pd.read_csv(NB + 'Table_V6_reversion_rates.csv'); pers = pd.read_csv(NB + 'Table_S_persistence_2015_2023.csv')
allc = pd.read_csv(NB + 'Table_S_city_sensitivity_K11.csv')
RED, GRAY = '#C1121F', '0.45'
fig = plt.figure(figsize=(7.4, 10.6))
gs = gridspec.GridSpec(4, 2, figure=fig, height_ratios=[1.0, 0.95, 0.16, 1.15], hspace=0.42, wspace=0.42)

# (a) rolling windows
ax = fig.add_subplot(gs[0, :]); xc = nf['window_start'] + 4
ax.axvspan(1979, 1999, color='#f3e8c8', alpha=0.5, lw=0, zorder=0)
ax.fill_between(xc, 0, nf['null_p95_pct'], color='#c9d6e3', alpha=0.6, lw=0, zorder=1, label='Variability only, up to the 95th percentile')
ax.axhline(nf['null_median_pct'].iloc[0], color='#4a5a6a', ls='--', lw=1.1, zorder=2, label='Variability only, median')
ax.plot(xc, nf['moved_pct_refit_rule'], color=GRAY, ls='--', marker='s', ms=3, lw=1.1, zorder=3, label='K-means refit (Table 1)')
ax.plot(xc, nf['moved_pct_fixed_rule'], color=RED, marker='o', ms=3.2, lw=1.8, zorder=4, label='Nearest baseline centroid')
for s, lab in {1979: '1979–1987', 1988: '1988–1996', 1997: '1997–2005', 2006: '2006–2014', 2015: '2015–2023'}.items():
    r = nf[nf['window_start'] == s].iloc[0]
    ax.plot(s + 4, r['moved_pct_fixed_rule'], 'o', ms=8, mfc='white', mec=RED, mew=1.6, zorder=5)
    ax.annotate(lab, (s + 4, r['moved_pct_fixed_rule']), xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8.5)
ax.axvline(2016, color='k', ls=':', lw=1.0, zorder=2)
ax.set_xlim(1981.5, 2020.5); ax.set_ylim(0, 21)
ax.set_xlabel('Center year of the nine-year window'); ax.set_ylabel('Cities outside their\nbaseline regime (%)')
ax.set_title('(a) Share of cities outside their baseline regime', loc='left')
ax.legend(loc='upper left', frameon=False, ncol=2, columnspacing=1.2); ax.grid(axis='y', color='0.9', lw=0.6)

# (b) trend vs variability
ax = fig.add_subplot(gs[1, 0])
order = ['trend-driven', 'both', 'interaction-only', 'variability-driven']
labels = {'trend-driven': 'Trend alone', 'both': 'Trend or variability alone', 'interaction-only': 'Both needed', 'variability-driven': 'Variability alone'}
cols = {'trend-driven': RED, 'both': '#F46036', 'interaction-only': '#8a9bb0', 'variability-driven': '#2E86AB'}
drv_lab = {'Precipitation': 'Precipi-\ntation', 'Tmax': 'Tmax', 'Tmin': 'Tmin', 'Dewpoint': 'Dewpoint'}
tot = cbd[order].sum(axis=1).to_numpy(); bottom = np.zeros(len(cbd))
for k in order:
    v = 100 * cbd[k].to_numpy() / tot
    ax.bar(range(len(cbd)), v, bottom=bottom, color=cols[k], edgecolor='white', lw=0.6, width=0.68, label=labels[k]); bottom += v
for i, n in enumerate(tot): ax.text(i, 101.5, '%d' % n, ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(range(len(cbd))); ax.set_xticklabels([drv_lab[d] for d in cbd['dominant driver']], fontsize=9)
ax.set_ylim(0, 112); ax.set_ylabel('Transitioning cities (%)'); ax.set_xlabel('Dominant driver')
ax.set_title('(b) Cause of the transition', loc='left')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), frameon=False, ncol=2, handlelength=1.0, columnspacing=1.0)

# (c) return rates
ax = fig.add_subplot(gs[1, 1]); x = np.arange(len(rr))
y = 100 * rr['back_rate'].to_numpy(); lo = 100 * rr['back_ci_lo'].to_numpy(); hi = 100 * rr['back_ci_hi'].to_numpy()
ax.bar(x, y, color=['#b8860b', '#b8860b', RED, RED], width=0.62, edgecolor='white')
ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt='none', ecolor='k', elinewidth=0.9, capsize=3)
for i in range(len(rr)): ax.text(x[i], hi[i] + 1.5, '%.0f%%' % y[i], ha='center', va='bottom', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(['1979–\n1987', '1988–\n1996', '1997–\n2005', '2006–\n2014'], fontsize=9)
ax.set_ylim(0, 70); ax.set_ylabel('Cities returning in the\nfollowing period (%)'); ax.set_xlabel('Period outside the baseline regime')
ax.set_title('(c) Return to the baseline regime', loc='left'); ax.grid(axis='y', color='0.9', lw=0.6)

# (d) map
import cartopy.crs as ccrs, cartopy.feature as cfeature
ax = fig.add_subplot(gs[3, :], projection=ccrs.PlateCarree())
ax.set_extent([-170, 180, -58, 78], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='#f4f4f2', zorder=0); ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0)
ax.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor='0.45', zorder=1)
for sp in ax.spines.values(): sp.set_visible(True)
kw = dict(transform=ccrs.PlateCarree())
ax.scatter(allc['lng'], allc['lat'], s=1.5, c='#c8ccd0', lw=0, zorder=2, **kw)
cls = {'established': ('#1b7837', 'o', 'Persistent'), 'robust new': (RED, '^', 'New and stable'),
       'boundary / uncertain': ('#F2B134', 's', 'Boundary or unstable')}
for k, (c, m, lab) in cls.items():
    d = pers[pers['final_class'] == k]
    ax.scatter(d['lng'], d['lat'], s=11, c=c, marker=m, edgecolors='k', linewidths=0.25, zorder=3, label='%s (%d)' % (lab, len(d)), **kw)
ax.set_title('(d) Persistence of the 2015–2023 transitions', loc='left')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), frameon=False, fontsize=9, markerscale=1.4, handletextpad=0.4, ncol=3, columnspacing=2.0)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight', dpi=170); print('saved', OUT)
