"""Builds reports/EnergeticPricing_report.pdf from experiments/results.

    python experiments/run_final_backtest.py   # replays 2026 with the shipped program
    python reports/build_report.py             # needs Chrome or Edge
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "reports")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import build_diagram
from build_diagram import FIG, browser

RES = ROOT / "experiments" / "results"
OUT = ROOT / "reports" / "EnergeticPricing_report.pdf"
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#a9a9a9", "#191919", "#666666", "#e6e6e6"
DAY = "2026-11-05"  # typical day: error and gain close to the median of Jul - Dec 2026
WEEK = ("2026-11-30", "2026-12-06")  # contains the highest prices of the year

plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "ytick.major.size": 0,
    "svg.fonttype": "none", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_months(d):
    e = d[["predicted", "day_before"]].sub(d["actual"], axis=0).abs().groupby(d.index.month).mean()
    fig, ax = plt.subplots(figsize=(8.2, 3))
    x = np.arange(len(e))
    for k, (c, color, label) in enumerate((("day_before", GRAY, "Same price as the day before"), ("predicted", BLUE, "Our model"))):
        bars = ax.bar(x + (k - 0.5) * 0.42, e[c], 0.38, color=color, label=label)
        if c == "predicted":
            ax.bar_label(bars, fmt="%.0f", fontsize=9, padding=2, color=INK)
    ax.set_xticks(x, [pd.Timestamp(2026, m, 1).strftime("%b") for m in e.index])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Mean error, EUR/MWh")
    ax.set_ylim(0, 50)
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.16))
    save(fig, "error_by_month")
    return e


def figure_week(d):
    w = d.loc[WEEK[0]:WEEK[1]]
    fig, ax = plt.subplots(figsize=(8.2, 3))
    ax.plot(w.index, w["actual"], color=INK, lw=1.8, label="Actual")
    ax.plot(w.index, w["predicted"], color=BLUE, lw=1.8, label="Predicted the day before")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set_xlim(w.index[0], w.index[-1])
    ax.set_ylabel("EUR/MWh")
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.16))
    save(fig, "example_week")


def figure_blocks(valid):
    ref = "LightGBM:2017:price:base"
    names = {"d1": "Change since the day before", "prices2": "Detailed past prices", "weatherDep": "Weather of 96 départements",
             "capacity": "Installed capacity", "gas2": "Changes in gas price", "weatherFR": "National weather",
             "weatherReg": "Weather of 13 regions", "neg": "Negative-price signals"}
    v = valid.loc[[f"{ref}+{b}:M" for b in names]].set_axis(list(names.values())).sort_values("MAE_gap", ascending=False)
    fig, ax = plt.subplots(figsize=(8.2, 3))
    ax.barh(v.index, v["MAE_gap"], 0.6, color=[BLUE if g + 2 * u < 0 else GRAY for g, u in zip(v["MAE_gap"], v["uncertainty"])])
    ax.errorbar(v["MAE_gap"], v.index, xerr=2 * v["uncertainty"], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in mean error, EUR/MWh (line: 95% interval)")
    save(fig, "variable_blocks")


def figure_quarters(q):
    w = q.loc[DAY]
    fig, ax = plt.subplots(figsize=(8.2, 3))
    hourly = w["predicted"].groupby(w.index.floor("h")).transform("mean")
    ax.step(w.index, hourly, where="post", color=GRAY, lw=1.4, label="Predicted, hourly")
    ax.step(w.index, w["actual"], where="post", color=INK, lw=1.8, label="Actual")
    ax.step(w.index, w["predicted"], where="post", color=BLUE, lw=1.8, label="Predicted, every 15 minutes")
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlim(w.index[0], w.index[-1])
    ax.set_ylabel("EUR/MWh")
    ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, 1.16))
    save(fig, "example_day")


def table(rows, head, align="") -> str:
    cell = lambda t, r: f"<{t}>" + f"</{t}><{t}>".join(str(c) for c in r) + f"</{t}>"
    return (f'<table class="{align}"><thead><tr>{cell("th", head)}</tr></thead><tbody>'
            + "".join(f"<tr>{cell('td', r)}</tr>" for r in rows) + "</tbody></table>")


CSS = """
@page{size:A4;margin:17mm 18mm 16mm}
*{box-sizing:border-box}body{font:10.5pt/1.5 "Segoe UI",Arial,sans-serif;color:#191919;margin:0}
h1{font-size:20pt;line-height:1.15;margin:0 0 4pt}h2{font-size:15pt;margin:20pt 0 6pt;break-after:avoid}
p{margin:0 0 7pt}ul{margin:0 0 8pt;padding-left:15pt}li{margin:2pt 0}
.lead{color:#666;margin-bottom:14pt}
img{width:100%;display:block}.side{display:grid;grid-template-columns:1fr 1fr;gap:18pt;align-items:start}figure{margin:8pt 0 10pt;break-inside:avoid}figcaption{font-weight:600;margin-bottom:4pt}
table{border-collapse:collapse;width:100%;margin:6pt 0 10pt;font-size:9.5pt;break-inside:avoid}
th{text-align:left;color:#666;font-weight:600;border-bottom:1.2pt solid #191919;padding:4pt 8pt 4pt 0}
td:first-child{min-width:78pt}td{border-bottom:.6pt solid #ddd;padding:4pt 8pt 4pt 0;vertical-align:top}
.num td:not(:first-child),.num th:not(:first-child){text-align:right}
code{font:9pt Consolas,monospace}
"""


def main():
    d = pd.read_parquet(RES / "final_backtest_2026.parquet")
    s = pd.read_csv(RES / "final_backtest_2026.csv", index_col=0)
    valid = pd.read_csv(RES / "price_models_valid.csv", index_col="config")
    nb_select = pd.read_csv(RES / "neighbours_select.csv", index_col="variant")
    nb_final = pd.read_csv(RES / "neighbours_2026.csv", index_col="variant")
    nb_output = pd.read_csv(RES / "neighbours_output.csv").query("period == '2026'").pivot(index="country", columns="source", values="error_pct")
    high, low = (f"{-float(x):.1f}" for x in nb_final.loc["net+d1", "vs_today"].split("[")[1].strip("]").split(", "))
    share = pd.read_csv(RES / "variable_groups.csv", index_col=0)["share"]
    m, n = s.loc["predicted"], s.loc["day_before"]
    FIG.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(RES / "final_backtest_2026_15min.parquet")
    q_final = pd.read_csv(RES / "quarter_2026.csv", index_col="method")
    q_select = pd.read_csv(RES / "quarter_select.csv", index_col="method")
    chosen = "lgbm_2_no_neighbours"
    build_diagram.main(m.MAE, q_final.loc[chosen, "MAE"], q_final.loc["flat", "MAE"])
    figure_quarters(q)
    months = figure_months(d)
    figure_week(d)
    figure_blocks(valid)

    err = (d["predicted"] - d["actual"]).abs()
    worst = err.groupby(d.index.normalize()).mean().nlargest(1)
    rich = "2017:price:base+d1+gas2+prices2"
    trio = "LightGBM&LightGBM_L1&XGBoost"
    early, late = months["predicted"].loc[1:8], months["predicted"].loc[9:12]
    img = lambda name: (FIG / f"{name}.png").as_uri()

    results = table([
        ["Our model", f"{m.MAE:.1f}", f"{m.RMSE:.1f}", f"{m.R2:.2f}", f"{m.day_rank:.2f}", f"{m.MAE_neg_price:.1f}"],
        ["Same price as the day before", f"{n.MAE:.1f}", f"{n.RMSE:.1f}", f"{n.R2:.2f}", f"{n.day_rank:.2f}", f"{n.MAE_neg_price:.1f}"],
    ], ["2026", "Mean error", "RMSE", "R²", "Hour ranking", "Error when price ≤ 0"], "num")
    models = table([[label, f"{valid.loc[c, 'MAE']:.1f}"] for label, c in (
        ("Same price as the day before", "day_before"), ("LightGBM, 20 basic variables", "LightGBM:2017:price:base:M"),
        ("Ridge (linear regression), 33 variables", f"Ridge:{rich}:M"), ("RandomForest, 33 variables", f"RandomForest:{rich}:M"),
        ("LightGBM, 33 variables", f"LightGBM:{rich}:M"), ("XGBoost, 33 variables", f"XGBoost:{rich}:M"),
        ("Average of 2 LightGBM + XGBoost, 33 variables", f"{trio}:{rich}:M"),
        ("Same average, 37 variables (before neighbours)", f"{trio}:{rich}+capacity+nuclear:M"))],
        ["Jul 2024 – Dec 2025", "Mean error, EUR/MWh"], "num")
    history = table([[a, f"{valid.loc[f'LightGBM:{b}:price:base:M', 'MAE']:.1f}"] for a, b in (
        ("Since October 2017", "2017"), ("Since 2017, without the 2021–2022 crisis", "2017x"), ("Since 2019", "2019"), ("Since 2021", "2021"), ("Since 2023", "2023"))],
        ["Training history", "Mean error"], "num")
    groups = table([[g, f"{v:.0%}"] for g, v in share.items()], ["Group of variables", "Share of the gain"], "num")
    neighbours = table([[label, f"{nb_select.loc[v, 'MAE']:.1f}", f"{nb_final.loc[v, 'MAE']:.1f}" if v in nb_final.index else "–"] for label, v in (
        ("Without neighbours, 37 variables", "today"), ("Wind and solar of the four countries", "wind_solar"),
        ("Residual load", "net"), ("Residual load, and its change since the day before (chosen, 45 variables)", "net+d1"))],
        ["Mean error, EUR/MWh", "Jul 2024 – Dec 2025", "2026"], "num")
    quarters = table([[label, f"{q_select.loc[k, 'MAE']:.1f}", f"{q_final.loc[k, 'MAE']:.1f}" if k in q_final.index else "–"] for label, k in (
        ("Same price as the day before", "yesterday"), ("Single model at 15 minutes, since October 2025", "direct since Oct 2025"),
        ("Hourly forecast, repeated four times", "flat"), ("Hourly forecast + mean gap of the last 28 days", "mean gap over 28 days"),
        ("Single model at 15 minutes, since 2017", "direct since 2017"), ("Hourly forecast + gap model (chosen)", chosen))],
        ["Mean error per quarter-hour, EUR/MWh", "Jan – Jun 2026", "Jul – Dec 2026"], "num")
    countries = table([[name, *(f"{nb_output.loc[c, k]:.1f}%" for k in ("wind", "solar", "load"))] for c, name in (
        ("DE", "Germany"), ("GB", "Great Britain"), ("ES", "Spain"), ("IT", "Italy"))],
        ["Mean error in 2026, share of the mean", "Wind", "Solar", "Load"], "num")
    variables = table([
        ["Supply and demand", "Load forecast by RTE, estimated wind, estimated solar, and residual load (load − wind − solar)", "4"],
        ["Since the day before", "Change in each of these four since the same hour the day before", "4"],
        ["Hour to hour", "Change in each of these four since the previous hour", "4"],
        ["Neighbours", "Residual load of Germany, Great Britain, Spain and Italy, and its change since the same hour the day before", "8"],
        ["Past prices", "Same hour 1, 2 and 7 days earlier; same-hour mean over 7 days; mean, minimum, maximum and last price of the day before", "8"],
        ["Gas", "Last known TTF close (D-2), and its change over 1, 7 and 28 days", "4"],
        ["Nuclear", "Mean output two days earlier, and its change over one week", "2"],
        ["Installed capacity", "Total solar and total wind capacity", "2"],
        ["Calendar", "Hour, day of week, month, day of year, weekend or public holiday, and cyclic versions of hour and month", "9"],
    ], ["Group", "Content", "Count"])
    sources = table([
        ["ENTSO-E", "Day-ahead price, RTE load forecast, actual solar, wind and nuclear output"],
        ["Open-Meteo", "Weather issued 48 h ahead (from February 2024) and observed weather (before), for 96 départements and 41 wind points"],
        ["ODRE and RTE", "Registry of generation sites, scaled to RTE's official regional capacity"],
        ["Yahoo Finance", "TTF gas front-month price"],
        ["Neighbours: load", "Day-ahead load forecasts from ENTSO-E (Germany, Spain, Italy); our own model for Great Britain"],
        ["Neighbours: actual output", "energy-charts.info (Germany, Spain, Italy) and NESO (Great Britain)"],
        ["Neighbours: capacity", "National registries and statistics, turned into 57 weather points"],
    ], ["Source", "Data"])

    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>EnergeticPricing: model report</title><style>{CSS}</style>
<h1>Forecasting the French day-ahead electricity price</h1>
<p class="lead">EnergeticPricing · model report · data up to 25 December 2026</p>
<p><b>In 2026 the model is wrong by {m.MAE:.1f} EUR/MWh on average, against {n.MAE:.1f} when copying the price of the day before:
{1 - m.MAE / n.MAE:.0%} less error.</b> It beats that benchmark in every month of the year. It forecasts the hourly prices of the next day, then each quarter-hour,
using only what is known before the auction closes at noon the day before.</p>
{results}
<p><i>Hour ranking</i> is the average daily rank correlation between predicted and actual hours: 1 means that the cheap and expensive hours
of each day are in exactly the right order. This is what a battery needs most.</p>
<p>Three limits to keep in mind:</p>
<ul><li>Errors rise when prices rise: {early.min():.0f} to {early.max():.0f} EUR/MWh from January to August, {late.min():.0f} to {late.max():.0f} from September to December.</li>
<li>Extreme days are missed. The worst one, {worst.index[0].day} {worst.index[0]:%B}, is off by {worst.iloc[0]:.0f} EUR/MWh on average.</li>
<li>Hours at or below zero are still off by {m.MAE_neg_price:.0f} EUR/MWh.</li></ul>
<h2>Results in 2026</h2>
<p>The whole year is replayed as in real life: every week, the price model is retrained on earlier days only, then predicts the next seven days one
day ahead, with weather forecasts issued 48 h ahead.</p>
<figure><figcaption>The model beats the benchmark every month, but its error rises in autumn</figcaption><img src="{img('error_by_month')}"></figure>
<p>Prices themselves rose from {d.loc['2026-01':'2026-08', 'actual'].mean():.0f} EUR/MWh on average in January–August to {d.loc['2026-09':, 'actual'].mean():.0f} in September–December.
Gas nearly tripled over a year, nuclear output was lower than in autumn 2025, and windless days created spikes.</p>
<h2>Every 15 minutes</h2>
<p>Since 1 October 2025 the auction sets a price for each quarter-hour. Prices often follow a sawtooth: they jump at the start of each hour and drift until the next.
Fifteen months are too short to learn price levels again, so the hourly model is kept and a small third model learns only the gap between each quarter-hour and its hour.</p>
{quarters}
<p>Every method was compared on January – June. July – December was scored once, with the chosen one: its error is {q_final.loc['flat', 'MAE'] - q_final.loc[chosen, 'MAE']:.1f} EUR/MWh lower than
repeating the hourly price, and it explains {q_final.loc[chosen, 'gap_R2']:.0%} of the variance within the hours. Most of the remaining error comes from the hourly level.</p>
<figure><figcaption>{pd.Timestamp(DAY).day} {pd.Timestamp(DAY):%B %Y}, a typical day: part of the sawtooth is caught, the level is the main error</figcaption><img src="{img('example_day')}"></figure>
<h2>How it works</h2>
<figure><img src="{img('model_diagram')}"></figure>
<figure><figcaption>The most expensive week: the shape is right, the peaks are underestimated</figcaption><img src="{img('example_week')}"></figure>
<h2>What makes the difference</h2>
<p>Every choice below was made on July 2024 – December 2025. The year 2026 was kept aside to score the chosen price model.</p>
<figure><figcaption>Effect of adding one group of variables to the 20 basic ones</figcaption><img src="{img('variable_blocks')}"></figure>
<p>Blue bars are clear gains; grey ones are too uncertain to conclude. Raw weather no longer helps once the other groups are in: wind and sun already come through step 1.
Planned nuclear outages were also tested and brought nothing measurable.</p>
{models}
<p>Long history helps, and even the 2021–2022 crisis is worth keeping. Once trained, the model relies mostly on past prices; the other groups correct them.</p>
<div class="side">{history}{groups}</div>
<p>Wind output is the other large gain. Reading the wind at 100 m near the real wind farms, instead of at 10 m in each prefecture, cuts the wind error from
19.2% to 15.2% of mean output in 2026. It lowers the price error by 0.6 EUR/MWh on the selection period.</p>
<h2>Neighbouring countries</h2>
<p>France trades power with its neighbours all day long, so a windy day in Germany also lowers the French price. The wind and solar models of step 1 are trained again for
four countries, with weather read near their own farms. The price model then receives the residual load of each: what is left for the other plants to supply.</p>
{neighbours}
<p>In 2026 this lowers the error by {nb_final.loc['today', 'MAE'] - nb_final.loc['net+d1', 'MAE']:.1f} EUR/MWh (95% interval: {low} to {high}). Most of the gain already comes from wind and solar.</p>
{countries}
<p>The British archive of load forecasts contains updates made after the auction. It is not used: a small model based on weather, calendar and past load replaces it.</p>
<h2>Variables of the price model</h2>
{variables}
<h2>Data</h2>
{sources}
<p>Three errors in the public data had to be corrected:</p>
<ul><li>From 15 September 2023 to 1 April 2024, and on some days of summer 2023, ENTSO-E published French solar and wind output one hour late. The solar day was visibly
off from the sun; wind was confirmed with RTE's éCO2mix data.</li>
<li>The registry dates small rooftop panels too early. It overstated solar capacity by about 90% in early 2015, hence the scaling to RTE's official level.</li>
<li>For Italy in 2025 and Spain from late May to December 2022, energy-charts keeps the first quarter-hour of each hour instead of the hourly mean, so output looks about
22 minutes late. It is corrected by interpolation, checked against ENTSO-E.</li></ul>
<h2>Limits and next steps</h2>
<ul><li>Before February 2024 there is no archive of weather forecasts, so the models learn from observed weather, which is more accurate than what is available live.</li>
<li>Two or three days ahead, the load forecast is not published yet: these forecasts are only indicative.</li>
<li>The CO2 price, hydro reservoirs and planned outages in neighbouring countries are not included.</li>
<li>Weather is hourly, so solar and wind are assumed to follow a straight line within each hour.</li>
<li>The quarter-hour model has only seen one autumn before 2026; it should improve as history builds up.</li>
<li>Planned: battery simulation.</li></ul>
</html>"""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        f = Path(tmp) / "report.html"
        f.write_text(page, encoding="utf-8")
        browser("--no-pdf-header-footer", f"--print-to-pdf={OUT}", f.as_uri())
    print(OUT)


if __name__ == "__main__":
    main()
