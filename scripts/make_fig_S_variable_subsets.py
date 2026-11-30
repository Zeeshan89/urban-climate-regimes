import os
# Supplementary figure: contribution of the input variables (rebuilt from Table_S_variable_subsets_K11.csv
# and the permutation-importance numbers printed by the Monte-Carlo cell of the notebook, run of 2026-11-28).
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
NB  = os.path.join(os.environ.get('DATA_DIR', '.'), '')
OUT = os.path.join(os.environ.get('FIG_DIR', 'figures'), '')+'Fig_S_variable_subsets_K11'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
df = pd.read_csv(NB + 'Table_S_variable_subsets_K11.csv')
VARS = ['Elevation', 'Dewpoint', 'Precipitation', 'Tmin', 'Tmax']
def members(s): return [v in [x.strip() for x in s.split('+')] for v in VARS]
full = df[df.n_variables == 5].iloc[0]
loo = {}
for _, r in df[df.n_variables == 4].iterrows():
    removed = [v for v, inc in zip(VARS, members(r.subset)) if not inc][0]; loo[removed] = (r.mean_ARI, r.std_ARI)
alone = {r.subset.strip(): (r.mean_ARI, r.std_ARI) for _, r in df[df.n_variables == 1].iterrows()}
perm = {'Tmin': (0.428, 0.011), 'Precipitation': (0.437, 0.024), 'Tmax': (0.439, 0.017), 'Dewpoint': (0.440, 0.013), 'Elevation': (0.619, 0.017)}
BLUE, ORANGE, GREEN, GRAY = '#2b6cb0', '#dd6b20', '#2f855a', '#4a5568'

fig = plt.figure(figsize=(7.0, 7.8))
# (c) all 31 combinations
sub = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 2.6], wspace=0.05)
d = df.sort_values('mean_ARI', ascending=False).reset_index(drop=True)
n = len(d); yy = np.arange(n)
axd = fig.add_subplot(sub[0, 0]); axb = fig.add_subplot(sub[0, 1], sharey=axd)
for i, r in d.iterrows():
    m = members(r.subset); inc = [j for j, f in enumerate(m) if f]
    axd.scatter(np.arange(5), [i]*5, s=28, c=['#1a202c' if f else '#e2e8f0' for f in m], zorder=3, lw=0)
    if len(inc) > 1: axd.plot([min(inc), max(inc)], [i, i], color='#1a202c', lw=1.2, zorder=2)
axd.set_xticks(np.arange(5)); axd.set_xticklabels(VARS, rotation=60, ha='right', fontsize=8.5)
axd.set_xlim(-0.6, 4.6); axd.set_yticks([]); axd.set_ylim(n - 0.5, -0.5)
for sp in axd.spines.values(): sp.set_visible(False)

axb.barh(yy, d.mean_ARI, xerr=d.std_ARI, color=BLUE, height=0.7, ecolor='k', error_kw=dict(lw=0.7, capsize=1.5))
for i, r in d.iterrows():
    axb.text(min(r.mean_ARI + r.std_ARI + 0.015, 1.08), i, '%.2f' % r.mean_ARI, va='center', fontsize=7.5)
axb.axvline(full.mean_ARI, color=GRAY, ls='--', lw=1)
axb.set_xlim(0, 1.12); axb.set_xlabel('ARI relative to the full classification')
axb.tick_params(axis='y', left=False, labelleft=False); axb.spines['left'].set_visible(False)
fig.savefig(OUT + '.pdf', bbox_inches='tight'); fig.savefig(OUT + '.png', bbox_inches='tight', dpi=170); print('saved', OUT)
