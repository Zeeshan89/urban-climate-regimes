# Robustness (alternative baselines) and implications (impact indicators, analog cities) for the Nature Cities paper.
# Uses the daily cache written by the notebook's V-block (cache_city_year_doy) and the per-city tables of the 2026-11-28 run.
import os, json, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

NB = os.path.join(os.environ.get('DATA_DIR', '.'), '')
FIGS = os.path.join(os.environ.get('FIG_DIR', 'figures'), '')
os.chdir(NB)
YEARS = np.arange(1979, 2024); ND = 366; K = 11; SEED = 42
VARS = ['tmin', 'tmax', 'precip', 'dew']
CODE2NAME = {3: 'Tropical Wet', 7: 'Tropical Wet/Humid', 4: 'Hot Semi-arid', 6: 'Sub-humid Subtropical', 5: 'Humid-subtropical',
             10: 'Mediterranean', 1: 'Subtropical Highlands', 11: 'Hot Arid', 2: 'Moist Mid-latitude', 9: 'Cold Semi-arid', 8: 'Continental Subarctic'}
PAPER_NO = {'Tropical Wet': 1, 'Tropical Wet/Humid': 2, 'Hot Semi-arid': 3, 'Sub-humid Subtropical': 4, 'Humid-subtropical': 5, 'Mediterranean': 6,
            'Subtropical Highlands': 7, 'Hot Arid': 8, 'Moist Mid-latitude': 9, 'Cold Semi-arid': 10, 'Continental Subarctic': 11}
CODES = sorted(CODE2NAME)                      # 1..11 (zone codes used in the notebook tables)

# ---------------- city tables ----------------
pop = pd.read_csv('Table_S_city_population_1999.csv'); el = pd.read_csv('Table_V0_elevation_artefact.csv'); tr = pd.read_csv('Table_V1_city_trajectories.csv')
assert (pop.city.values == el.city.values).all() and (pop.city.values == tr.city.values).all()
city = pop.city.values; lat = pop.lat.values; lng = pop.lng.values; population = pop.population.values.astype(float)
topo = el.topo_20mean.values.astype(float); zone_base = tr.zone_base.values.astype(int); paper_mover = el.paper_mover.values.astype(bool)
NC = len(city); print('cities', NC)

# ---------------- daily cache ----------------
D = {v: np.load(f'cache_city_year_doy/V_{v}.npy') for v in VARS}
if np.nanmedian(D['dew'][:, :200]) > 100: D['dew'] = D['dew'] - 273.15; print('dewpoint converted K -> degC')
print('dew sample degC', np.nanmean(D['dew'][0, 0]))
def yidx(y0, y1): return np.where((YEARS >= y0) & (YEARS <= y1))[0]
def clim(y0, y1): return {v: np.nanmean(D[v][yidx(y0, y1)].astype(np.float64), axis=0) for v in VARS}
TOPO366 = np.repeat(topo.reshape(-1, 1), ND, axis=1)
def feats_raw(m): return np.hstack([TOPO366, np.sort(m['dew'], 1), np.sort(m['precip'], 1), np.sort(m['tmin'], 1), np.sort(m['tmax'], 1)])

# ---------------- main baseline (1979-1999), reproduced from the cache ----------------
Xb_raw = feats_raw(clim(1979, 1999))
imp = SimpleImputer(strategy='mean').fit(Xb_raw); sc = StandardScaler().fit(imp.transform(Xb_raw))
Xb = sc.transform(imp.transform(Xb_raw))
cent = np.vstack([Xb[zone_base == c].mean(0) for c in CODES])          # centroid of each zone code (k-means centroid = mean of members)
near = np.array(CODES)[cdist(Xb, cent, 'sqeuclidean').argmin(1)]
print('nearest-centroid reproduces baseline labels for %.2f%% of cities' % (100 * (near == zone_base).mean()))
Xl = sc.transform(imp.transform(feats_raw(clim(2015, 2023))))
def refit(Xs, centroids):
    km = KMeans(n_clusters=K, init=centroids, n_init=1, random_state=SEED)
    with threadpool_limits(limits=1): lab = km.fit_predict(Xs)
    return lab
zone_last = np.array(CODES)[refit(Xl, cent)]
mov = zone_last != zone_base
print('2015-2023 movers (refit rule): %d (%.1f%%)   paper: 1,106 (17.9%%)   agreement with paper mover flag: %.2f%%' % (mov.sum(), 100 * mov.mean(), 100 * (mov == paper_mover).mean()))
pw = pd.crosstab(zone_base, zone_last)
def path_counts(zb, zl, n=6):
    s = pd.Series(1, index=pd.MultiIndex.from_arrays([zb, zl])).groupby(level=[0, 1]).sum()
    s = s[[a != b for a, b in s.index]].sort_values(ascending=False)
    return [(CODE2NAME[a], CODE2NAME[b], int(k)) for (a, b), k in s.head(n).items()]
print('top pathways:', path_counts(zone_base, zone_last))

# ---------------- robustness 1: alternative baselines ----------------
ALT = [(1979, 1996), (1982, 2002), (1985, 2005), (1979, 2008)]
rows = []
for (y0, y1) in [(1979, 1999)] + ALT:
    Xa_raw = feats_raw(clim(y0, y1)); impa = SimpleImputer(strategy='mean').fit(Xa_raw); sca = StandardScaler().fit(impa.transform(Xa_raw))
    Xa = sca.transform(impa.transform(Xa_raw))
    if (y0, y1) == (1979, 1999):
        lab_a = np.array([CODES.index(c) for c in zone_base]); cent_a = cent
    else:
        km = KMeans(n_clusters=K, n_init=10, random_state=SEED)
        with threadpool_limits(limits=1): lab_a = km.fit_predict(Xa)
        cent_a = km.cluster_centers_
    # match alternative clusters to the main zones (maximum overlap)
    conf = np.zeros((K, K), int)
    for i in range(K):
        for j, c in enumerate(CODES): conf[i, j] = int(((lab_a == i) & (zone_base == c)).sum())
    r, cidx = linear_sum_assignment(-conf); amap = {int(i): CODES[int(j)] for i, j in zip(r, cidx)}
    zb_alt = np.array([amap[i] for i in lab_a]); agree = 100 * (zb_alt == zone_base).mean(); ari = adjusted_rand_score(zone_base, zb_alt)
    Xl_a = sca.transform(impa.transform(feats_raw(clim(2015, 2023))))
    zl_alt = np.array([amap[i] for i in refit(Xl_a, cent_a)]); share_refit = 100 * (zl_alt != zb_alt).mean()
    zl_fix = np.array([amap[i] for i in cdist(Xl_a, cent_a, 'sqeuclidean').argmin(1)]); share_fix = 100 * (zl_fix != zb_alt).mean()
    # 2006-2014 as well (refit)
    X6_a = sca.transform(impa.transform(feats_raw(clim(2006, 2014)))); z6_alt = np.array([amap[i] for i in refit(X6_a, cent_a)]); share6 = 100 * (z6_alt != zb_alt).mean()
    pc = path_counts(zb_alt, zl_alt, 3)
    # share of 2015-2023 movers of the main analysis that are also movers here
    both = 100 * ((zl_alt != zb_alt) & mov).sum() / mov.sum()
    rows.append(dict(baseline=f'{y0}--{y1}', years=y1 - y0 + 1, agreement_pct=round(agree, 1), ARI=round(ari, 3), share_2006_2014=round(share6, 1),
                     share_2015_2023_refit=round(share_refit, 1), share_2015_2023_fixed=round(share_fix, 1), main_movers_also_moving_pct=round(both, 1),
                     pathway1='%s to %s (%d)' % pc[0], pathway2='%s to %s (%d)' % pc[1], pathway3='%s to %s (%d)' % pc[2]))
    print(rows[-1])
alt = pd.DataFrame(rows); alt.to_csv('Table_S_alternative_baselines.csv', index=False)

# ---------------- implications 1: impact indicators ----------------
tmean = (D['tmin'] + D['tmax']) / 2.0
def annual(arr, func):
    """per-year, per-city indicator; NaN when fewer than 300 valid days; counts scaled to 365 days."""
    fin = np.isfinite(arr).sum(2); out = func(arr); out = np.where(fin >= 300, out * (365.0 / np.maximum(fin, 1)), np.nan); return out
IND = {
 'dry_days':     ('Dry days (precipitation below 1 mm)', 'days per year', annual(D['precip'], lambda a: np.nansum(a < 1.0, axis=2))),
 'heavy_days':   ('Heavy-rain days (20 mm or more)', 'days per year', annual(D['precip'], lambda a: np.nansum(a >= 20.0, axis=2))),
 'precip_total': ('Annual precipitation', 'mm per year', annual(D['precip'], lambda a: np.nansum(a, axis=2))),
 'hot_days':     ('Hot days (maximum temperature 35 °C or more)', 'days per year', annual(D['tmax'], lambda a: np.nansum(a >= 35.0, axis=2))),
 'hot_nights':   ('Hot nights (minimum temperature 25 °C or more)', 'days per year', annual(D['tmin'], lambda a: np.nansum(a >= 25.0, axis=2))),
 'humid_days':   ('Humid days (dewpoint temperature 24 °C or more)', 'days per year', annual(D['dew'], lambda a: np.nansum(a >= 24.0, axis=2))),
 'cdd':          ('Cooling degree days (base 18 °C)', 'degree days per year', annual(tmean, lambda a: np.nansum(np.clip(a - 18.0, 0, None), axis=2))),
}
yb, yl = yidx(1979, 1999), yidx(2015, 2023)
per_city = pd.DataFrame({'city': city, 'lat': lat, 'lng': lng, 'population': population, 'zone_base': [CODE2NAME[c] for c in zone_base],
                         'zone_2015_2023': [CODE2NAME[c] for c in zone_last], 'transition': mov})
for k, (name, unit, arr) in IND.items():
    b = np.nanmean(arr[yb], axis=0); l = np.nanmean(arr[yl], axis=0)
    per_city[k + '_base'] = b; per_city[k + '_last'] = l; per_city[k + '_change'] = l - b
per_city.to_csv('Table_S_city_impact_indicators.csv', index=False)
groups = [('Cities keeping their regime', ~mov), ('All transitioning cities', mov)]
for a, b, n in path_counts(zone_base, zone_last, 6):
    groups.append((f'{a} to {b}', (zone_base == [c for c, nm in CODE2NAME.items() if nm == a][0]) & (zone_last == [c for c, nm in CODE2NAME.items() if nm == b][0])))
g_rows = []
for gname, m in groups:
    r = dict(group=gname, n=int(m.sum()), population_M=round(population[m].sum() / 1e6, 1))
    for k in IND:
        ch = per_city[k + '_change'].values[m]; ok = np.isfinite(ch)
        r[k + '_base'] = round(float(np.nanmean(per_city[k + '_base'].values[m])), 1); r[k + '_last'] = round(float(np.nanmean(per_city[k + '_last'].values[m])), 1)
        r[k + '_change'] = round(float(np.nanmean(ch)), 1); r[k + '_ci'] = round(float(1.96 * np.nanstd(ch, ddof=1) / np.sqrt(ok.sum())), 1)
        r[k + '_change_popw'] = round(float(np.nansum(ch * population[m]) / np.nansum(population[m][ok])), 1)
    g_rows.append(r)
grp = pd.DataFrame(g_rows); grp.to_csv('Table_S_impact_indicators_groups.csv', index=False)
print(grp[['group', 'n', 'population_M', 'dry_days_change', 'heavy_days_change', 'hot_days_change', 'hot_nights_change', 'humid_days_change', 'cdd_change']].to_string())
# people in cities with large gains
for k, thr in [('hot_days', 10), ('dry_days', 10), ('humid_days', 10)]:
    ch = per_city[k + '_change'].values; print(f'{k}: cities with gain >= {thr}: all {int(np.nansum(ch >= thr))} (pop {population[ch >= thr].sum()/1e6:.0f} M), transitioning {int(np.nansum((ch >= thr) & mov))} (pop {population[(ch >= thr) & mov].sum()/1e6:.0f} M)')

# ---------------- implications 2: analog cities ----------------
top = np.argsort(-population * mov)[:10]
a_rows = []
for i in top:
    dest = zone_last[i]; cand = np.where((~mov) & (zone_base == dest))[0]
    d = np.linalg.norm(Xb[cand] - Xl[i], axis=1); j = cand[d.argmin()]
    # also the nearest stable city of the baseline regime to the city's own baseline climate, as a check
    a_rows.append(dict(city=city[i], population_M=round(population[i] / 1e6, 1), baseline_regime=CODE2NAME[zone_base[i]], regime_2015_2023=CODE2NAME[dest],
                       analog_city=city[j], analog_lat=round(lat[j], 2), analog_lng=round(lng[j], 2), distance=round(float(d.min()), 2),
                       own_baseline_distance_to_regime_centroid=round(float(np.linalg.norm(Xb[i] - cent[CODES.index(zone_base[i])])), 2)))
an = pd.DataFrame(a_rows); an.to_csv('Table_S_analog_cities.csv', index=False); print(an[['city', 'population_M', 'baseline_regime', 'regime_2015_2023', 'analog_city', 'distance']].to_string())
json.dump({'movers': int(mov.sum()), 'share': round(100 * mov.mean(), 1)}, open('analysis_robustness_summary.json', 'w'))
print('done')
