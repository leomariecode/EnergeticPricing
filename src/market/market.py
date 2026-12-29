"""EnergyMarket: load the data, learn, forecast a day every 15 minutes, measure the error."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.models import price, quarter

# Weather forecasts degrade quickly, and the load forecast is only published for D+1.
MAX_FORWARD_DAYS = 3
DAY = pd.Timedelta(days=1)
ACTUAL, PREDICTED = "#2a78d6", "#eb6834"


class EnergyMarket:
    """Forecast of the French day-ahead price, every 15 minutes (step="1h" for hourly prices).

        market = EnergyMarket()
        market.initialize()            # data up to tomorrow
        market.learn()                 # price model (the output model is already applied)
        market.predict("2026-12-29")   # a past or future day (D+3 at most)
        market.backtest("2026-11-01", "2026-11-30")
    """

    def __init__(self):
        self.series = None    # raw national series, one row per hour
        self.features = None  # variables of the price model
        self.model = None
        self.quarters = None  # price and load forecast every 15 minutes
        self.load_replaced = []  # days whose load forecast is not published yet

    # ------------------------------------------------------------------
    def initialize(self, end=None) -> None:
        """Downloads what is missing and estimates output, up to `end` (tomorrow by default)."""
        end = pd.Timestamp.now().normalize() + DAY if end is None else pd.Timestamp(end).normalize()
        self._use(price.load_series(f"{end:%Y-%m-%d}"))
        self.quarters = self._fill_quarters(quarter.load_quarters(f"{end:%Y-%m-%d}"))
        print(f"[EnergyMarket] Data from {self.series.index.min():%Y-%m-%d} to {end:%Y-%m-%d}, "
              f"prices known until {self.last_priced_day:%Y-%m-%d}")

    def _use(self, series: pd.DataFrame) -> None:
        recent = series.index >= pd.Timestamp.now().normalize()
        missing = series.index[recent & series["load_forecast"].isna().to_numpy()]
        self.load_replaced = list(missing.normalize().unique())
        self.series = self._fill_missing(series)
        self.features = price.add_features(self.series)
        known = self.series["price"].last_valid_index()
        # Last day whose prices are known up to 23:00.
        self.last_priced_day = (known + pd.Timedelta(hours=1)).normalize() - DAY

    @staticmethod
    def _fill_missing(series: pd.DataFrame) -> pd.DataFrame:
        # Last days only: what is not published yet when forecasting.
        s = series.copy()
        recent = s.index >= pd.Timestamp.now().normalize()
        missing = recent & s["load_forecast"].isna().to_numpy()
        if missing.any():
            week_ago = s["load_forecast"].reindex(s.index - 7 * DAY).set_axis(s.index)
            s.loc[missing, "load_forecast"] = week_ago[missing]
            days = ", ".join(f"{d:%Y-%m-%d}" for d in s.index[missing].normalize().unique())
            print(f"[EnergyMarket] WARNING: load forecast not published yet ({days}), replaced "
                  "by that of the week before. Very uncertain forecast.")
        nuclear = ["nuclear_gen_d2", "nuclear_gen_d2_trend"]
        s.loc[recent, nuclear] = s[nuclear].ffill()[recent]
        return s

    @staticmethod
    def _fill_quarters(q: pd.DataFrame) -> pd.DataFrame:
        # Load not published yet: that of the week before, as for the hours.
        missing = (q.index >= pd.Timestamp.now().normalize()) & q["load_forecast"].isna().to_numpy()
        week_ago = q["load_forecast"].reindex(q.index - 7 * DAY).set_axis(q.index)
        return q.assign(load_forecast=q["load_forecast"].where(~missing, week_ago))

    # ------------------------------------------------------------------
    def learn(self) -> None:
        """Trains the price model on all known prices."""
        self._require_data()
        before = self.last_priced_day + DAY
        print(f"[EnergyMarket] Training on prices from {price.GAS_START} to {self.last_priced_day:%Y-%m-%d}")
        self.model = price.PriceModel().fit(self.features, before=before)

    def predict(self, date, plot: bool = True, step: str = "15min") -> pd.DataFrame:
        """Prices of one day: columns 'predicted' and 'actual' (NaN if not published yet).

        step: "15min" (since 1 November 2025, one month after the market moved to it) or "1h".

        Past day: the model is retrained on earlier days only, as if we were the day before.
        More than one day after the last known prices, missing prices are replaced by their own
        forecast, day after day.
        """
        self._require_data()
        date = pd.Timestamp(date).normalize()
        self._check_step(step, date)
        limit = pd.Timestamp.now().normalize() + MAX_FORWARD_DAYS * DAY
        if not pd.Timestamp(price.GAS_START) + 365 * DAY <= date <= limit:
            raise ValueError(f"Date out of range: one year of training is needed, and {limit:%Y-%m-%d} at most.")
        if date > self.features.index.max().normalize():
            self.initialize(date)

        if date <= self.last_priced_day:
            model = price.PriceModel().fit(self.features, before=date)
            predicted = model.predict(self._day(self.features, date))
        else:
            if self.model is None or self.model.before <= self.last_priced_day:
                self.learn()
            series, features = self.series.copy(), self.features
            day = self.last_priced_day + DAY
            while True:
                predicted = self.model.predict(self._day(features, day))
                if day == date:
                    break
                print(f"[EnergyMarket] Price of {day:%Y-%m-%d} unknown: replaced by its forecast")
                series.loc[predicted.index, "price"] = series.loc[predicted.index, "price"].fillna(predicted)
                features = price.add_features(series)
                day += DAY

        if step == "1h":
            actual = self._day(self.series, date)["price"]
        else:
            t = quarter.add_features(self.quarters, self.features)
            day = self._day(t, date)
            gaps = quarter.GapModel().fit(t, before=date).predict(day)
            predicted, actual = quarter.spread(predicted, day.index) + gaps, day["price"]
        out = pd.DataFrame({"predicted": predicted, "actual": actual})
        self._report(out, f"Prices on {date:%Y-%m-%d}", plot, "%H:%M")
        return out

    def backtest(self, start, end=None, plot: bool = True, step: str = "15min") -> pd.DataFrame:
        """Replays a period as in real life: retrained every week on the past only."""
        self._require_data()
        start = pd.Timestamp(start).normalize()
        self._check_step(step, start)
        end = self.last_priced_day if end is None else pd.Timestamp(end).normalize()
        predicted, actual = price.walk_forward(self.features, start, end), self.series["price"]
        if step == "15min":
            gaps = quarter.walk_forward(quarter.add_features(self.quarters, self.features), start, end)
            predicted, actual = quarter.spread(predicted, gaps.index) + gaps, self.quarters["price"]
        out = pd.DataFrame({"predicted": predicted, "actual": actual.reindex(predicted.index)})
        naive = actual.reindex(out.index - DAY).set_axis(out.index)
        self._report(out, f"From {start:%Y-%m-%d} to {end:%Y-%m-%d}", plot, "%d %b")
        print(f"  Same price as the day before: mean error {(naive - out['actual']).abs().mean():.1f} EUR/MWh")
        return out

    # ------------------------------------------------------------------
    def _require_data(self):
        if self.features is None:
            raise RuntimeError("Call initialize() first.")

    @staticmethod
    def _check_step(step: str, date: pd.Timestamp) -> None:
        if step not in ("15min", "1h"):
            raise ValueError('step must be "15min" or "1h".')
        if step == "15min" and date < quarter.FIRST_DAY:
            raise ValueError(f'No quarter-hour forecast before {quarter.FIRST_DAY:%Y-%m-%d}: use step="1h".')

    @staticmethod
    def _day(df: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
        out = df[(df.index >= day) & (df.index < day + DAY)]
        if out.empty:
            raise ValueError(f"No data for {day:%Y-%m-%d}.")
        return out

    @staticmethod
    def _report(d: pd.DataFrame, title: str, plot: bool, fmt: str) -> None:
        p = d["predicted"]
        print(f"{title}: mean predicted price {p.mean():.1f} EUR/MWh "
              f"(min {p.min():.1f} on {p.idxmin():%m-%d %H:%M}, max {p.max():.1f} on {p.idxmax():%m-%d %H:%M})")
        if d["actual"].notna().any():
            e = (d["predicted"] - d["actual"]).dropna()
            print(f"  Mean actual price {d['actual'].mean():.1f}, mean error {e.abs().mean():.1f} EUR/MWh")
        if not plot:
            return
        fig, ax = plt.subplots(figsize=(11, 4.5))
        if d["actual"].notna().any():
            ax.plot(d.index, d["actual"], color=ACTUAL, lw=2, label="Actual")
        ax.plot(d.index, d["predicted"], color=PREDICTED, lw=2, ls="--", label="Predicted")
        ax.set(title=title, ylabel="EUR/MWh", xlim=(d.index[0], d.index[-1]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        plt.show()
