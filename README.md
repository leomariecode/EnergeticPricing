# EnergeticPricing: forecasting French day-ahead power prices

Forecasts the prices of the French day-ahead auction for the next day, every 15 minutes or every hour, using only what is known before gate closure (D-1, 12:00).

**In 2026 the mean error of the hourly price is 17.2 EUR/MWh, against 31.6 when copying the price of the day before (−45%).** Full results: [PDF report](reports/EnergeticPricing_report.pdf).

![How the model works](reports/figures/model_diagram.png)

## Results

2026 replayed as in real life: retrained every week on the past only, with weather forecasts issued 48 h ahead. Every choice was made on Jul 2024 – Dec 2025.

| 2026 | Mean error (EUR/MWh) | R² | Ranking of the hours of a day |
|---|---|---|---|
| Same price as the day before | 31.6 | 0.68 | 0.79 |
| **Our model** | **17.2** | **0.91** | **0.92** |

Every 15 minutes (Jul – Dec 2026, a period with high prices, never used to choose the method):

| Jul – Dec 2026 | Mean error (EUR/MWh) |
|---|---|
| Same price as the day before | 37.9 |
| Hourly forecast repeated four times | 22.7 |
| **Hourly forecast + quarter-hour model** | **21.1** |

![Error by month](reports/figures/error_by_month.png)

- Solar output is estimated with a mean error of 12.3% of mean output, wind with 15.2%.
- The biggest gains come from the change in load, wind and solar since the day before, detailed past prices, and 100 m wind near the real wind farms.
- The residual load (load − wind − solar) of Germany, Great Britain, Spain and Italy lowers the 2026 error from 19.4 to 17.2. Their wind and solar are estimated with the same method as for France.
- Errors are about 55% higher in September–December 2026 than before, when gas and prices soared. Extreme days and negative prices remain hard.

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
market.predict("2026-12-29")                 # 96 prices; past day, or up to D+3
market.predict("2026-12-29", step="1h")      # 24 prices
market.backtest("2026-11-01", "2026-11-30")  # replays a period
```

## Website

**[energetic-pricing.onrender.com](https://energetic-pricing.onrender.com)**: forecast against actual price for a day, a month and the year, plus the year in 3D (D3.js and Three.js).

It updates itself every day ([daily.yml](.github/workflows/daily.yml)):

1. In the morning, GitHub Actions downloads the last days and forecasts tomorrow before the auction (12:00).
2. In the afternoon, it adds the published prices.
3. It pushes the result to the `live` branch, which Render serves.

GitHub starts scheduled runs up to 8 hours late, so one is launched every hour and decides what to do ([schedule.py](src/web/schedule.py)): one that arrives shortly before 09:12 (Paris) waits, then forecasts; those with nothing to do stop.

A stored forecast is never changed. Those made before the auction carry the time they were made; the others are marked as replayed. The raw data is kept in a private repository, `EnergeticPricing-data`. The workflow needs two secrets: `ENTSOE_API_KEY`, and `DATA_KEY` (SSH key of that repository).

To run it on your computer (does not change the online site):

```bash
python -m src.web.update                  # forecasts the missing days, adds the published prices
python -m http.server 8000 -d site        # then open http://localhost:8000
```

## Repository

```
src/data/loader.py         prices, load, gas, nuclear, weather, installed capacity
src/data/wind_sites.py     100 m wind at 41 points near the wind farms
src/data/neighbours.py     weather, capacity, output and load of DE, GB, ES, IT
src/data/cache.py          incremental cache: only missing days are downloaded
src/data/download.py       downloads everything in one command
src/models/renewables.py   step 1: solar and wind output
src/models/neighbours.py   step 1 for the neighbouring countries: residual load
src/models/price.py        step 2: price
src/models/quarter.py      step 3: quarter-hours within each hour
src/market/market.py       EnergyMarket: load, learn, predict, backtest
src/web/update.py          data of the website
src/web/schedule.py        what each hourly run has to do
site/                      the website (static)
.github/workflows/         daily update of the website
experiments/               comparisons behind each choice, and the 2026 replay
reports/                   diagram and PDF report, with the scripts that build them
tests/                     includes checks that no future information is used
```

To rebuild the report: `python experiments/run_final_backtest.py`, then `python reports/build_report.py` (needs Chrome or Edge).

## Data

| Source | Content |
|---|---|
| [ENTSO-E](https://transparency.entsoe.eu) | Day-ahead price, load forecasts (FR, DE, ES, IT), actual solar, wind and nuclear output |
| [Open-Meteo](https://open-meteo.com) | Weather issued 48 h ahead, and observed weather (ERA5) before February 2024 |
| [ODRE registry](https://odre.opendatasoft.com/explore/dataset/registre-national-installation-production-stockage-electricite-agrege/), [RTE capacity](https://odre.opendatasoft.com/explore/dataset/parc-regional-annuel-prod-eolien-solaire/) | Installed solar and wind capacity |
| Yahoo Finance (`TTF=F`) | TTF gas price |
| [energy-charts](https://energy-charts.info), [NESO](https://www.neso.energy/data-portal/historic-generation-mix) | Actual output of the neighbouring countries |
| MaStR (DE), REPD (GB), Terna (IT), WRI and REE (ES) | Their installed capacity, see `experiments/build_neighbour_sites.py` |

ENTSO-E's own wind and solar forecasts are deliberately not used: they may be published after the auction, and the goal is an independent forecast.

## Limits and next steps

- The market has only been priced every 15 minutes since October 2025: there is little history to learn from. Quarter-hour forecasts start in November 2025.
- Not included yet: CO2 price, hydro reservoirs, planned outages abroad.
- Planned: battery simulation.

---
Léo Marie
