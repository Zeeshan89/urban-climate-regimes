import os
# Analog cities: ten most populous transitioning cities whose nearest analog lies within a distance of 15 in climate space.
import numpy as np, pandas as pd, os
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
NB = os.path.join(os.environ.get('DATA_DIR', '.'), '')
os.chdir(NB); YEARS = np.arange(1979, 2024); ND = 366; K = 11; SEED = 42; VARS = ['tmin', 'tmax', 'precip', 'dew']; DMAX = 15.0
CODE2NAME = {3: 'Tropical Wet', 7: 'Tropical Wet/Humid', 4: 'Hot Semi-arid', 6: 'Sub-humid Subtropical', 5: 'Humid-subtropical', 10: 'Mediterranean', 1: 'Subtropical Highlands', 11: 'Hot Arid', 2: 'Moist Mid-latitude', 9: 'Cold Semi-arid', 8: 'Continental Subarctic'}
CODES = sorted(CODE2NAME)
pop = pd.read_csv('Table_S_city_population_1999.csv'); el = pd.read_csv('Table_V0_elevation_artefact.csv'); tr = pd.read_csv('Table_V1_city_trajectories.csv')
city = pop.city.values; lat = pop.lat.values; lng = pop.lng.values; population = pop.population.values.astype(float); topo = el.topo_20mean.values.astype(float); zone_base = tr.zone_base.values.astype(int)
D = {v: np.load(f'cache_city_year_doy/V_{v}.npy') for v in VARS}
if np.nanmedian(D['dew'][:, :200]) > 100: D['dew'] = D['dew'] - 273.15
def yidx(y0, y1): return np.where((YEARS >= y0) & (YEARS <= y1))[0]
def clim(y0, y1): return {v: np.nanmean(D[v][yidx(y0, y1)].astype(np.float64), axis=0) for v in VARS}
T = np.repeat(topo.reshape(-1, 1), ND, axis=1)
def feats(m): return np.hstack([T, np.sort(m['dew'], 1), np.sort(m['precip'], 1), np.sort(m['tmin'], 1), np.sort(m['tmax'], 1)])
Xb_raw = feats(clim(1979, 1999)); imp = SimpleImputer(strategy='mean').fit(Xb_raw); sc = StandardScaler().fit(imp.transform(Xb_raw)); Xb = sc.transform(imp.transform(Xb_raw))
cent = np.vstack([Xb[zone_base == c].mean(0) for c in CODES]); Xl = sc.transform(imp.transform(feats(clim(2015, 2023))))
km = KMeans(n_clusters=K, init=cent, n_init=1, random_state=SEED)
with threadpool_limits(limits=1): zone_last = np.array(CODES)[km.fit_predict(Xl)]
mov = zone_last != zone_base; assert mov.sum() == 1106
w = pd.read_csv(os.path.join(os.environ.get('DATA_DIR', '.'), 'worldcities.csv'))
def country(a, b):
    d = (w.lat - a) ** 2 + (w.lng - b) ** 2; i = d.idxmin(); return w.loc[i, 'country'] if d.min() < 0.01 else ''
rows = []
for i in np.argsort(-population * mov):
    if not mov[i]: break
    cand = np.where((~mov) & (zone_base == zone_last[i]))[0]; d = np.linalg.norm(Xb[cand] - Xl[i], axis=1); j = cand[d.argmin()]
    if d.min() > DMAX: print('skipped (no close analog):', city[i], round(float(d.min()), 1)); continue
    rows.append(dict(city=city[i], country=country(lat[i], lng[i]), population_M=round(population[i] / 1e6, 1), baseline_regime=CODE2NAME[zone_base[i]], regime_2015_2023=CODE2NAME[zone_last[i]],
                     analog_city=city[j], analog_country=country(lat[j], lng[j]), analog_lat=round(lat[j], 2), analog_lng=round(lng[j], 2), distance=round(float(d.min()), 1)))
    if len(rows) == 10: break
an = pd.DataFrame(rows); an.to_csv('Table_S_analog_cities.csv', index=False); print(an[['city', 'country', 'population_M', 'baseline_regime', 'regime_2015_2023', 'analog_city', 'analog_country', 'distance']].to_string())
# share of all transitioning cities with a close analog
close = 0
for i in np.where(mov)[0]:
    cand = np.where((~mov) & (zone_base == zone_last[i]))[0]; close += np.linalg.norm(Xb[cand] - Xl[i], axis=1).min() <= DMAX
print('transitioning cities with an analog within %.0f: %d of %d (%.0f%%)' % (DMAX, close, mov.sum(), 100 * close / mov.sum()))
