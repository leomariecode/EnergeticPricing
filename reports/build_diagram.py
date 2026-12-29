"""Draws the model diagram: reports/figures/model_diagram.png.

    python reports/build_diagram.py        # needs Chrome or Edge
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

FIG = Path(__file__).resolve().parent / "figures"
BROWSERS = [
    "chrome", "google-chrome", "chromium", "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def browser(*args: str) -> None:
    exe = next((p for b in BROWSERS if (p := shutil.which(b))), None)
    if exe is None:
        raise SystemExit("Chrome or Edge not found: needed to draw the diagram and the report.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}", *args],
                       check=True, capture_output=True, timeout=180)


CSS = """
*{box-sizing:border-box;margin:0}
body{width:1600px;padding:44px 48px 40px;background:#fff;color:#191919;font:20px/1.4 "Segoe UI",Arial,sans-serif}
h1{font-size:38px;line-height:1.2;font-weight:650}
.sub{color:#555;font-size:22px;margin-top:6px}
.cols{display:grid;grid-template-columns:1fr 1fr 1fr;gap:0 28px;margin-top:30px}
.stage{font-size:22px;font-weight:650;padding-bottom:12px;border-bottom:3px solid #191919;margin-bottom:18px}
.stage span{font-weight:400;color:#555}
.two{grid-column:span 2}.three{grid-column:span 3}
.card{border:1.5px solid #cfcfcf;border-radius:10px;padding:16px 20px;background:#fff}
.card h3{font-size:22px;font-weight:650;margin-bottom:6px}
.card ul{padding-left:20px}.card li{margin:3px 0}
.src{color:#666;font-size:17px;margin-top:8px}
.model{background:#e9f2fd;border-color:#257de0}
.out{background:#fdeee5;border-color:#f47230}
.tag{font-size:17px;color:#444}
.arrow{height:46px;display:flex;justify-content:center}
.err{font-weight:650}
.direct{display:flex;flex-direction:column;gap:12px}
.direct .card{flex:1;padding:10px 20px;display:flex;flex-direction:column;justify-content:center}.direct h3{margin-bottom:2px}
.chips{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.chip{border:1.5px solid #cfcfcf;border-radius:8px;padding:10px 14px}
.chip b{font-weight:650}.chip i{font-style:normal;color:#666;display:block;font-size:17px;line-height:1.35}
.trio{display:grid;grid-template-columns:1fr 1fr 1fr;gap:28px}
.final{display:flex;justify-content:space-between;align-items:center;gap:40px;padding:20px 28px}
.final h3{font-size:28px}.big{font-size:34px;font-weight:650;white-space:nowrap}
.legend{display:flex;gap:34px;margin-top:26px;color:#444;font-size:18px}
.legend b{display:inline-block;width:22px;height:22px;border-radius:5px;border:1.5px solid #cfcfcf;vertical-align:-4px;margin-right:9px}
"""

ARROW = ('<div class="arrow {}"><svg width="24" height="46"><path d="M12 5V34" stroke="#191919" stroke-width="2.5"/>'
         '<path d="M4 31L12 42L20 31Z" fill="#191919"/></svg></div>')

TEXT = dict(
    title="How tomorrow's price is forecast",
    sub="Three consecutive steps. Every input is known before the auction closes at noon the day before.",
    s1="Step 1 <span>· how much solar and wind?</span>", s1b="Direct price inputs",
    sun=("Solar inputs", ["Forecast irradiance: France and 13 regions", "Forecast temperature and cloud cover", "Installed solar capacity",
                          "Hour, day of year"], "Open-Meteo (forecast issued 48 h ahead), ODRE registry and RTE"),
    wind=("Wind inputs", ["Forecast 100 m wind at 41 points near wind farms", "10 m wind, gusts, direction, temperature",
                          "Power curve, neighbouring hours", "Installed wind capacity, onshore and offshore"],
          "Open-Meteo (forecast issued 48 h ahead), ODRE registry and RTE"),
    direct=[("Load forecast", "by RTE for the next day · ENTSO-E"), ("Past prices", "last 7 days · ENTSO-E"),
            ("TTF gas", "last known close, 2 days earlier · Yahoo Finance"), ("Nuclear output", "2 days earlier · ENTSO-E"),
            ("Installed capacity", "solar and wind · ODRE and RTE"), ("Calendar", "hour, day, weekends, public holidays")],
    neighbours=("Neighbours' residual load, MW", "Load − wind − solar in Germany, Great Britain, Spain and Italy. "
                "Wind and solar come from the same two models, trained for each country."),
    msun=("Solar LightGBM", "Learns from actual output since 2016.<br>Retrained every month."),
    mwind=("Wind LightGBM", "Learns from actual output since 2016.<br>Retrained every month."),
    osun=("Estimated solar, MW", "Error in 2026: 12.3%"), owind=("Estimated wind, MW", "Error in 2026: 15.2%"),
    s2="Step 2 <span>· what price? First, 45 variables are built for each hour</span>",
    chips=[("Supply and demand", 4, "load, wind, solar, and what is left to supply"),
           ("Since the day before", 4, "change from yesterday, same hour"),
           ("Hour to hour", 4, "fast ramps up and down"),
           ("Neighbours", 8, "residual load of 4 countries, and its change from yesterday"),
           ("Past prices", 8, "same hour, mean, minimum, maximum"),
           ("Gas", 4, "level, and change over 1, 7 and 28 days"), ("Nuclear", 2, "level and one-week trend"),
           ("Installed capacity", 2, "solar and wind"), ("Calendar", 9, "hour, day, month, weekend or holiday")],
    trio=[("LightGBM", "focuses on large errors"), ("LightGBM (absolute error)", "less sensitive to extreme prices"),
          ("XGBoost", "builds its trees differently")],
    learn="All three learn from prices since October 2017 and are retrained every week. Their average is used.",
    hourly=("Hourly prices, EUR/MWh", "Error in 2026: {mae} EUR/MWh. Same price as the day before: 31.6"),
    s3="Step 3 <span>· how does the price move within each hour?</span>",
    quarter_in=("Quarter-hour inputs", "Gaps seen on past days at the same time, RTE load forecast every 15 minutes, slope of wind, solar and residual load"),
    quarter=("Two small LightGBM", "Learn the gap between each quarter-hour and its hour, since October 2025. Average of the two."),
    final=("Output: 96 quarter-hour prices, in EUR/MWh", "Hourly price + gap. Repeating the hourly price four times: {flat} EUR/MWh"), big="Jul–Dec 2026 error: {q} EUR/MWh",
    legend=("Inputs", "Models", "Outputs"))


def html(mae: float, q: float, flat: float) -> str:
    t = TEXT
    down = ARROW.format("")

    def inputs(c, extra=""):
        items = "".join(f"<li>{x}</li>" for x in c[1])
        return f'<div class="card"{extra}><h3>{c[0]}</h3><ul>{items}</ul><p class="src">{c[2]}</p></div>'

    def box(c, kind):
        return f'<div class="card {kind}"><h3>{c[0]}</h3><div class="tag">{c[1]}</div></div>'

    direct = "".join(f'<div class="card"><h3>{n}</h3><div class="tag">{s}</div></div>' for n, s in t["direct"]) + box(t["neighbours"], "out")
    chips = "".join(f'<div class="chip"><b>{n}</b> ({k})<i>{s}</i></div>' for n, k, s in t["chips"])
    trio = "".join(box(m, "model") for m in t["trio"])
    colors = ("#fff", "#e9f2fd;border-color:#257de0", "#fdeee5;border-color:#f47230")
    legend = "".join(f'<span><b style="background:{c}"></b>{n}</span>' for c, n in zip(colors, t["legend"]))
    num = dict(mae=f"{mae:.1f}", q=f"{q:.1f}", flat=f"{flat:.1f}")
    hourly, final = (tuple(x.format(**num) for x in t[k]) for k in ("hourly", "final"))
    return f"""<!doctype html><meta charset="utf-8"><style>{CSS}</style>
<h1>{t['title']}</h1><p class="sub">{t['sub']}</p>
<div class="cols">
  <div class="stage two">{t['s1']}</div><div class="stage">{t['s1b']}</div>
  {inputs(t['sun'])}{inputs(t['wind'])}<div class="direct" style="grid-row:span 5">{direct}</div>
  {down}{down}
  {box(t['msun'], 'model')}{box(t['mwind'], 'model')}
  {down}{down}
  {box(t['osun'], 'out')}{box(t['owind'], 'out')}
  {down}{down}{down}
  <div class="stage three">{t['s2']}</div>
  <div class="three chips">{chips}</div>
  {ARROW.format('three')}
  <div class="three trio">{trio}</div>
  <p class="three" style="margin-top:14px">{t['learn']}</p>
  {ARROW.format('three')}
  <div class="stage three">{t['s3']}</div>
  <div class="three trio">{box(hourly, 'out')}{box(t['quarter_in'], '')}{box(t['quarter'], 'model')}</div>
  {ARROW.format('three')}
  <div class="three card out final"><div><h3>{final[0]}</h3><div class="tag" style="font-size:20px">{final[1]}</div></div><div class="big">{t['big'].format(**num)}</div></div>
</div>
<div class="legend">{legend}</div>"""


def main(mae: float = 17.2, q: float = 21.1, flat: float = 22.7) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "diagram.html"
        page.write_text(html(mae, q, flat), encoding="utf-8")
        browser("--force-device-scale-factor=1.5", "--window-size=1600,1960",
                f"--screenshot={FIG / 'model_diagram.png'}", page.as_uri())


if __name__ == "__main__":
    main()
