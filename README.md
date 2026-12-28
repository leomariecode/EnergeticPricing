# EnergeticPricing: forecasting French day-ahead power prices

Forecasts the 24 hourly prices of the French day-ahead auction for the next day, using only what is known before gate closure (D-1, 12:00).

**In 2026 the mean error is 19.4 EUR/MWh, against 31.6 when copying the price of the day before (−39%).** Full results: [PDF report](reports/EnergeticPricing_report.pdf).

![How the model works](reports/figures/model_diagram.png)

## Results

2026 replayed as in real life: retrained every week on the past only, with weather forecasts issued 48 h ahead. Every choice was made on Jul 2024 – Dec 2025.

| 2026 | Mean error (EUR/MWh) | R² | Ranking of the hours of a day |
|---|---|---|---|
| Same price as the day before | 31.6 | 0.68 | 0.79 |
| **Our model** | **19.4** | **0.89** | **0.92** |

![Error by month](reports/figures/error_by_month.png)

- Solar output is estimated with a mean error of 12.3% of mean output, wind with 15.2%.
- The biggest gains come from the change in load, wind and solar since the day before, detailed past prices, and 100 m wind near the real wind farms.
- Errors nearly double in September–December 2026, when gas and prices soared. Extreme days and negative prices remain hard.

## Use it

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # add your ENTSO-E API key (free, on request)
python -m src.data.download       # first time: may take days (free API quotas), resumable
python -m pytest
```

Then open `main.ipynb`, or:

```python
from src.market.market import EnergyMarket

market = EnergyMarket()
market.initialize()                          # downloads what is missing, estimates solar and wind
market.learn()                               # trains the price model
market.predict("2026-12-29")                 # past day, or up to D+3
market.backtest("2026-11-01", "2026-11-30")  # replays a period
```

## Repository

```
src/data/loader.py         prices, load, gas, nuclear, weather, installed capacity
src/data/wind_sites.py     100 m wind at 41 points near the wind farms
src/data/cache.py          incremental cache: only missing days are downloaded
src/data/download.py       downloads everything in one command
src/models/renewables.py   step 1: solar and wind output
src/models/price.py        step 2: price
src/market/market.py       EnergyMarket: load, learn, predict, backtest
experiments/               comparisons behind each choice, and the 2026 replay
reports/                   diagram and PDF report, with the scripts that build them
tests/                     includes checks that no future information is used
```

To rebuild the report: `python experiments/run_final_backtest.py`, then `python reports/build_report.py` (needs Chrome or Edge).

## Data

| Source | Content |
|---|---|
| [ENTSO-E](https://transparency.entsoe.eu) | Day-ahead price, RTE load forecast, actual solar, wind and nuclear output |
| [Open-Meteo](https://open-meteo.com) | Weather issued 48 h ahead, and observed weather (ERA5) before February 2024 |
| [ODRE registry](https://odre.opendatasoft.com/explore/dataset/registre-national-installation-production-stockage-electricite-agrege/), [RTE capacity](https://odre.opendatasoft.com/explore/dataset/parc-regional-annuel-prod-eolien-solaire/) | Installed solar and wind capacity |
| Yahoo Finance (`TTF=F`) | TTF gas price |

ENTSO-E's own wind and solar forecasts are deliberately not used: they may be published after the auction, and the goal is an independent forecast.

## Limits and next steps

- Hourly prices only, whereas the market has been priced every 15 minutes since October 2025.
- Not included yet: CO2 price, hydro reservoirs, wind and solar of neighbouring countries.
- Planned: 15-minute step, neighbouring countries, then battery simulation.

---
Léo Marie
