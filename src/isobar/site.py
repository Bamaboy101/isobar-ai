"""Build the static GitHub Pages forecast table from forecasts/latest.json."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from .cities import CITIES, ROOT

CSS = """
:root { color-scheme: light dark; font-family: system-ui, sans-serif; }
body { max-width: 1500px; margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }
h1 { margin-bottom: .2rem; }
.meta { opacity: .75; }
.table-wrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; }
th, td { padding: .55rem .6rem; border-bottom: 1px solid #8885; text-align: right; white-space: nowrap; }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; }
tr:hover { background: #8881; }
.error { color: #d55; }
.note { max-width: 75ch; opacity: .85; }
footer { margin-top: 2rem; font-size: .9rem; opacity: .8; }
@media (max-width: 700px) { body { margin: 1rem auto; padding: 0 .5rem; } th, td { padding: .4rem; } }
"""


def display(target, decimals=1):
    if not target or target.get("status") == "unavailable":
        return "N/A"
    low, high = target["range_80pct"]
    return f"{target['best_guess']:.{decimals}f} {target['unit']} ({low:.{decimals}f}–{high:.{decimals}f})"


def build_site():
    source = ROOT / "forecasts" / "latest.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = []
    for code, city in CITIES.items():
        entry = data.get("airports", {}).get(code)
        if not entry or entry.get("status") != "ok":
            message = html.escape((entry or {}).get("error", "Forecast has not run yet"))
            rows.append(f'<tr><td>{html.escape(city.city)}<br><span class="meta">{html.escape(city.country)} · {code}</span></td>'
                        f'<td colspan="8" class="error">{message}</td></tr>')
            continue
        rain = entry["rain_chance"]
        rain_text = "under 1%" if rain < 0.005 else f"{rain * 100:.0f}%"
        rows.append(
            f'<tr><td>{html.escape(entry["city"])}<br><span class="meta">{html.escape(entry["country"])} · {code}</span></td>'
            f'<td>{html.escape(entry["predicting_date"])}</td>'
            f'<td>{display(entry["high"])}</td><td>{display(entry["low"])}</td>'
            f'<td>{rain_text}</td><td>{display(entry["wind_max"])}</td>'
            f'<td>{display(entry["pressure_mean"])}</td><td>{display(entry["humidity_mean"])}</td></tr>'
        )
    updated = html.escape(data.get("updated_at_utc", "not yet run"))
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="1800"><title>Isobar AI city forecasts</title><style>{CSS}</style></head>
<body><h1>Isobar AI</h1><p class="meta">Airport forecasts corrected from major weather services · Updated {updated}</p>
<p class="note">Each city uses information available by 18:00 local time the evening before.
Temperature, wind, humidity and available pressure cells show the best guess with the 80% range in parentheses.
Pressure (14 airports) and humidity (99 airports) are shown only where the model beat ECMWF. Air quality is not included.</p>
<div class="table-wrap"><table><thead><tr><th>City</th><th>Date</th><th>High (80%)</th><th>Low (80%)</th>
<th>Rain chance</th><th>Max wind (80%)</th><th>Mean pressure (80%)</th><th>Mean humidity (80%)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<footer>Forecasts and models are derived from CC BY 4.0 data. Credit Open-Meteo, ECMWF, NOAA GFS,
DWD ICON and Iowa Environmental Mesonet. Open-Meteo's free API is for non-commercial use.
Weather forecasts are estimates, not safety advice. Built by Faraz Malik.</footer></body></html>
"""
    destination = ROOT / "site"
    (destination / "forecasts").mkdir(parents=True, exist_ok=True)
    (destination / "index.html").write_text(document, encoding="utf-8")
    shutil.copyfile(source, destination / "forecasts" / "latest.json")
    return destination / "index.html"


def main():
    print(build_site())


if __name__ == "__main__":
    main()
