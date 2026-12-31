# Karun River | Three-day high-flow prediction

Can recent flow and seasonality identify unusually high discharge near Ahvaz three days ahead? This retrospective study uses 10,227 daily model values from 1997–2024. [گزارش فارسی](REPORT.fa.md)

**Research only.** A high-flow day is a statistical proxy for flood potential. No flood extent, damage, observed gauge level or official warning threshold is available here.

![Daily modeled and predicted discharge in 2019](results/flow.svg)

## Results

Across 2,919 target days from 4 January 2017 through 31 December 2024, 181 exceeded the training 95th percentile of 2,469.58 m³/s.

| Method | MAE (m³/s) | Hits | Misses | False positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Carry today's flow forward | 635.8 | 54 | 127 | 127 | 29.8% | 29.8% |
| Ridge on log discharge | 456.7 | 18 | 163 | 26 | 40.9% | 9.9% |
| Class-balanced logistic regression | — | 152 | 29 | 809 | 15.8% | 84.0% |

Ridge reduced mean absolute error by 28% but missed most extremes. The classifier caught more high-flow days at the cost of over five false positives per hit. Consecutive days count separately. The classifier was added after examining the regression results, so this comparison is exploratory. A fresh evaluation period is needed.

## Reproduce

From the repository root with Python 3.11 or newer, run

    python -m pip install -r requirements.txt
    python src/forecast.py

The script checks daily continuity and nonnegative finite values, computes [monthly statistics](results/monthly.csv), fits both models and regenerates the chart, [daily predictions](results/hindcasts.csv) and [metrics](results/metrics.json). No API key or network is required after installation.

Features include log discharge today and 1, 2, 3, 7 and 14 days ago, trailing 3-, 7- and 30-day log means and annual sine/cosine terms. Training targets end in December 2016. Scaling uses training rows only. The classifier flags scores of at least 0.5. Class weighting makes these scores unsuitable as calibrated probabilities.

## Data provenance

Contains modified Copernicus Emergency Management Service [GloFAS](https://www.globalfloods.eu/) information via the [Open-Meteo Flood API](https://open-meteo.com/en/docs/flood-api) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The [snapshot](data/karun.json) is the fifth cell from [this grid query](https://flood-api.open-meteo.com/v1/flood?latitude=31.325,31.325,31.325,31.375,31.375,31.375,31.275,31.275,31.275&longitude=48.625,48.675,48.725,48.625,48.675,48.725,48.625,48.675,48.725&daily=river_discharge&start_date=1997-01-01&end_date=2024-12-31&cell_selection=nearest). It preserves the API values in m³/s, UTC. The default product may blend model versions.

The closest cell to the Ahvaz reference point averaged just 0.38 m³/s. A neighboring chain of cells showed consistent main-channel flows. We selected 31.375° N, 48.675° E (mean 672 m³/s) using the full grid history. This location is an approximation. The modeled peak of 31,260 m³/s in March 2019 requires independent verification. Reanalysis may be released with a delay, so real-time lead time is unverified.

Before operational use, validate against local gauge and inundation records, incorporate rainfall forecasts and reservoir releases, and test event-level warning performance on independent years.

## Author

Romina Shokouhyniaky

## Copyright

Copyright © 2026 Romina Shokouhyniaky. All rights reserved.

[Scope and third-party materials](COPYRIGHT.md)
