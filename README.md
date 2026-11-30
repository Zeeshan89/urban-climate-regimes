# Accelerating shifts of global cities into new climate regimes

Code for the analyses and figures of the manuscript "Accelerating shifts of global cities into new climate regimes" (Aslam et al., submitted to *Nature Cities*).

The study classifies 6,164 cities with populations above 100,000 into eleven climate regimes for a 1979–1999 baseline, using daily minimum and maximum temperature, dewpoint temperature, precipitation, and elevation, and tracks every city across five nine-year periods from 1979 to 2023.

## Contents

| Path | Purpose |
|---|---|
| `notebooks/Reanalysis_11_clusters.ipynb` | Main analysis: data extraction, baseline K-means classification (K = 11), sensitivity tests, per-period classification, distribution changes and KS tests, trends, dominant drivers, relative margin, population and elevation analyses, natural variability and persistence analyses, and most figures. Outputs are cleared. |
| `scripts/analysis_robustness_implications.py` | Alternative baseline periods, impact indicators (dry days, heavy-rain days, hot days, hot nights, humid days, cooling degree days), and analog cities. |
| `scripts/analysis_analog_cities.py` | Analog cities for the most populous transitioning cities. |
| `scripts/make_fig_impact_indicators.py` | Main figure of impact indicators. |
| `scripts/make_fig_S_variability.py` | Supplementary figure on natural variability and persistence. |
| `scripts/make_fig_S_toe.py` | Supplementary figure on time of emergence. |
| `scripts/make_fig_S_variable_subsets.py` | Supplementary figure on input-variable combinations. |

## Order of execution

1. Run the notebook from top to bottom. It writes the per-city tables (`Table_*.csv`) and the daily cache `cache_city_year_doy/` used by the scripts.
2. Run the scripts from the notebook's working directory:

```bash
export DATA_DIR=/path/to/notebook/working/directory
export FIG_DIR=figures
python scripts/analysis_robustness_implications.py
python scripts/analysis_analog_cities.py
python scripts/make_fig_impact_indicators.py
python scripts/make_fig_S_variability.py
python scripts/make_fig_S_toe.py
python scripts/make_fig_S_variable_subsets.py
```

## Data

All input data are publicly available and are not redistributed here.

- CPC Global Unified daily minimum and maximum temperature and precipitation, NOAA Physical Sciences Laboratory: https://psl.noaa.gov
- ERA5 hourly 2 m dewpoint temperature, Copernicus Climate Change Service Climate Data Store: https://cds.climate.copernicus.eu
- GTOPO30 global elevation, USGS EROS Center: https://www.usgs.gov/centers/eros
- Global Urban Polygons and Points Dataset (GUPPD), NASA SEDAC: https://sedac.ciesin.columbia.edu
- World cities database, SimpleMaps: https://simplemaps.com/data/world-cities

The notebook expects these files in its working directory under the names used in the reading cells.

## Requirements

Python 3.11 or later with the packages in `requirements.txt`.
