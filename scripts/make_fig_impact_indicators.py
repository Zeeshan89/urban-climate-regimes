import os
# Main figure: change in impact-relevant indicators between the baseline and 2015-2023, by group (from Table_S_impact_indicators_groups.csv)
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
NB  = os.path.join(os.environ.get('DATA_DIR', '.'), '')
OUT = os.path.join(os.environ.get('FIG_DIR', 'figures'), '')+'Fig_impact_indicators_K11'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 9.5, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.labelsize': 9.5,
                     'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
g = pd.read_csv(NB + 'Table_S_impact_indicators_groups.csv')
IND = [('dry_days', '(a) Dry days', 'Days per year'), ('heavy_days', '(b) Heavy-rain days', 'Days per year'), ('hot_days', '(c) Hot days', 'Days per year'),
       ('hot_nights', '(d) Hot nights', 'Days per year'), ('humid_days', '(e) Humid days', 'Days per year'), ('cdd', '(f) Cooling degree days', 'Degree days per year')]
labels = []
for _, r in g.iterrows():
    nm = r['group']
    if ' to ' in nm: a, b = nm.split(' to '); nm = a + ' \u2192\n' + b
    elif nm.startswith('Cities keeping'): nm = 'Cities keeping\ntheir regime'
    elif nm.startswith('All transitioning'): nm = 'All transitioning\ncities'
    labels.append('%s (%d)' % (nm, r['n']))
cols = ['#8a9bb0', '#C1121F'] + ['#F46036', '#e9a23b', '#2E86AB', '#1b7837', '#6a51a3', '#b8860b']
fig, axes = plt.subplots(2, 3, figsize=(7.4, 7.4), sharey=True)
y = np.arange(len(g))[::-1]
for ax, (k, title, unit) in zip(axes.ravel(), IND):
    ax.barh(y, g[k + '_change'], xerr=g[k + '_ci'], color=cols, height=0.66, ecolor='k', error_kw=dict(lw=0.8, capsize=2))
    ax.axvline(0, color='k', lw=0.8); ax.set_title(title, loc='left', fontsize=9.2); ax.set_xlabel(unit); ax.grid(axis='x', color='0.9', lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.6, linespacing=0.95)
for ax in axes[:, 1:].ravel(): ax.tick_params(axis='y', length=0)
fig.subplots_adjust(left=0.22, right=0.99, top=0.96, bottom=0.07, wspace=0.12, hspace=0.38)
fig.savefig(OUT + '.pdf'); fig.savefig(OUT + '.png', dpi=170); print('saved', OUT)
