# EnergeticPricing: forecasting French day-ahead power prices

Machine-learning model that forecasts the 24 hourly prices of the French day-ahead auction (EPEX Spot FR) for day D+1, using information available before gate closure (D-1, 12:00 CET).

## Results

Two consecutive LightGBM models: weather + installed capacity → **wind and solar output**, then output + load forecast + gas + past prices + weather → **price**.

Walk-forward backtest, Jul 2024 – Dec 2026, hourly. Both models are retrained every month on past data only. Weather inputs are the **forecasts issued 48 h ahead**, not the weather that actually occurred.

| Price model | MAE (EUR/MWh) | R² |
|---|---|---|
| Naive: same hour D-1 | 25.4 | 0.68 |
| No renewable output estimate | 19.5 | 0.84 |
| + output from a physical formula | 19.4 | 0.84 |
| **+ output from the ML model (main)** | **18.9 (−25% vs naive)** | **0.84** |
| Same, with observed weather *(not achievable live)* | 18.8 | 0.84 |

| Output model | Mean absolute error, % of mean output | Correlation |
|---|---|---|
| Solar | 14.7% | 0.98 |
| Wind | 22.0% | 0.93 |

- The gain of the two-stage model over the single-stage one is small but significant: 0.56 EUR/MWh (95% interval 0.24–0.88, weekly bootstrap).
- These scores predate the December 27 capacity fix (see Data) and will be recomputed.
- Errors grew sharply in H2 2026 (MAE 29.6), as did those of the naive benchmark (37.1).
- Hours at or below 0 EUR (7.4% of the test) are still over-forecast by 6.4 EUR/MWh on average.

Reproduce with `python experiments/run_two_stage.py`. The [PDF report](reports/EnergeticPricing_report.pdf) and `experiments/run_ablations.py` outputs dated October 2026 **predate the December 2026 pipeline fixes** and are kept for history only.

## Data

| Source | Content |
|---|---|
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) | FR day-ahead price (target), day-ahead load forecast, neighbour prices |
| [Open-Meteo](https://open-meteo.com) | Hourly weather (ERA5 archive + forecast) for the 96 départements |
| [ODRE national registry](https://odre.opendatasoft.com/explore/dataset/registre-national-installation-production-stockage-electricite-agrege/) | Solar and wind capacity per département with commissioning dates |
| [RTE installed capacity](https://odre.opendatasoft.com/explore/dataset/parc-regional-annuel-prod-eolien-solaire/) | Official yearly level per region. The registry is scaled to it: it backdates small rooftop solar and overstated 2015 solar capacity by about 90% |
| Yahoo Finance (`TTF=F`) | TTF gas front-month, lagged 2 days |
| ENTSO-E (nuclear) | Actual nuclear output (D-2) and planned unavailability messages (tested, not retained) |
| INSEE, `holidays` | Population per département, French public holidays |

## Methodology

- **No look-ahead.** Every feature is aligned with what is known at D-1 noon: price lags D-1/D-7, gas settlement D-2, day-ahead forecasts only.
- **Features from market structure.** Residual load (load − wind − solar) and its ramps, wind and solar output estimated by a first model, département-level weather (480 columns), calendar and holidays.
- **Same weather everywhere.** `EnergyMarket` trains and predicts on forecasts issued 48 h ahead, as in the backtest.
- **Validation.** `EnergyMarket.learn` uses `TimeSeriesSplit` with 5 expanding folds. LightGBM picks its number of trees by early stopping on the tail of the *training* window, then is refitted on the whole window. Naive benchmarks are scored on the same folds.
- **Models.** Ridge (linear baseline) and LightGBM, plus an auxiliary spike classifier.

## Project structure

```
src/
  data/loader.py              data collection (ENTSO-E, Open-Meteo, TTF, registry)
  data/cache.py               incremental parquet cache (provisional days are re-fetched)
  data/download.py            downloads every source in one command
  models/pricing_from_meteo.py feature engineering, training, rolling CV, prediction
  models/renewables.py        wind and solar output model (feeds the price model)
  market/market.py            EnergyMarket: high-level API (load → learn → predict a day)
experiments/
  run_ablations.py            full ablation: feature blocks × models + naive benchmarks
  run_output_models.py        model, history length and corrections for wind and solar output
  run_two_stage.py            walk-forward backtest of the two consecutive models
  results/                    metrics per fold, last-fold predictions, feature importances
reports/
  build_report.py             builds the PDF report from experiments/results
  variables.md                every model input, explained (in French)
tests/                        regression tests (pytest)
main.ipynb                    interactive walkthrough
data/Geographie/              départements geometry, population, prefecture coordinates
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your ENTSO-E API key (free, on request)
python -m src.data.download --start 2023-01-01 --nuclear --neighbours  # resumable; Open-Meteo free quotas make it slow
python -m pytest tests
python experiments/run_ablations.py   # ~1 h the first time (downloads are cached)
python reports/build_report.py
```

Forecast a given day from the notebook:

```python
from src.market.market import EnergyMarket
market = EnergyMarket(start="2023-01-01", end="2026-12-25", freq="1h")
market.initialize()
market.learn("LightGBM")
market.predict_from_meteo("2026-12-27")   # up to D+3; past dates return the out-of-sample backtest prediction
```

## Limitations and next steps

- ENTSO-E wind and solar forecasts are deliberately not used: they may legally be published as late as 18:00 on D-1 (Regulation 543/2013, art. 14), after the auction. Wind and solar output is estimated by our own model from weather and installed capacity instead.
- Archived weather forecasts only start in February 2024; earlier training data uses observed weather (ERA5).
- The ENTSO-E API serves only the *last* revision of each REMIT unavailability message, and the archive was republished in Oct. 2025. An as-of-D-1 view of nuclear outages, including forced outages, needs a source with the full revision history. Hydro reservoir levels, interconnection capacities and CO2 price are not included yet.
- Beyond D+1 the ENTSO-E load forecast is not published yet and missing prices are replaced by their own forecasts: treat D+2 and D+3 as indicative.
- The model only produces point forecasts. Next steps: quantile models (quantile LightGBM) scored with pinball loss, then a P&L backtest (battery arbitrage, DA vs intraday).

---
Léo Marie
