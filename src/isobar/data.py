"""Public observations and forecast inputs, with a strict 18:00 local cutoff.

Both training and daily prediction use these functions. A forecast hour uses the
24-hour-old model run only when that run was published by 18:00 local the day
before; otherwise it uses the 48-hour-old run. No later observation is used as
an input.
"""
from __future__ import annotations

import io
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .cities import City

CUTOFF_HOUR = 18
MIN_HOURS_DAY, MIN_HOURS_EARLY = 20, 15
MODELS = {
    "ifs": {"api": "ecmwf_ifs025", "delay_h": 8.5},
    "aifs": {"api": "ecmwf_aifs025_single", "delay_h": 7.0},
    "gfs": {"api": "gfs_global", "delay_h": 7.5},
    "icon": {"api": "icon_global", "delay_h": 6.5},
}
WEATHER_QUESTIONS = {
    "wind_max": ("sknt", "wind_speed_10m", "max"),
    "pressure_mean": ("mslp", "pressure_msl", "mean"),
    "humidity_mean": ("relh", "relative_humidity_2m", "mean"),
}
HEADERS = {"User-Agent": "isobar-ai/0.1 (public airport forecasting)"}
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FORECAST_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"


def get(url, params, tries=6):
    """Download with bounded retries and respect a server-supplied retry delay."""
    last = None
    for attempt in range(tries):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=180)
            if response.status_code == 200 and response.text.strip():
                return response
            last = f"HTTP {response.status_code}: {response.text[:200]}"
            retry_after = response.headers.get("Retry-After", "")
            if response.status_code == 429 and retry_after.isdigit():
                time.sleep(int(retry_after))
                continue
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed after {tries} tries ({url}): {last}")


def target_day(city: City, now_utc: datetime, grace_min=30):
    """Return the day after the latest passed 18:00 local cutoff, plus cutoff."""
    now_local = now_utc.astimezone(city.tz)
    today = now_local.date()
    cutoff_today = datetime(today.year, today.month, today.day, CUTOFF_HOUR, tzinfo=city.tz)
    cutoff_day = today if now_local >= cutoff_today + timedelta(minutes=grace_min) else today - timedelta(days=1)
    cutoff = datetime(cutoff_day.year, cutoff_day.month, cutoff_day.day, CUTOFF_HOUR, tzinfo=city.tz)
    return cutoff_day + timedelta(days=1), cutoff


def cutoff_utc(local_day: pd.Series, time_zone: str) -> pd.Series:
    """18:00 local on the day before each local day, in UTC.

    Built from the local calendar date, so it also works where daylight saving
    time starts at local midnight (that midnight does not exist).
    """
    evening_before = local_day - pd.Timedelta(hours=24 - CUTOFF_HOUR)
    return evening_before.dt.tz_localize(time_zone, ambiguous=False, nonexistent="shift_forward").dt.tz_convert("UTC")


def fetch_metar(city: City, start: date, end_exclusive: date):
    """Fetch routine and special airport reports, using six-month chunks for training."""
    frames = []
    chunk_start = start
    while chunk_start < end_exclusive:
        chunk_end = min(chunk_start + timedelta(days=182), end_exclusive)
        params = [
            ("station", city.iem),
            ("data", "tmpf"), ("data", "wxcodes"), ("data", "sknt"),
            ("data", "mslp"), ("data", "relh"),
            ("year1", chunk_start.year), ("month1", chunk_start.month), ("day1", chunk_start.day),
            ("year2", chunk_end.year), ("month2", chunk_end.month), ("day2", chunk_end.day),
            ("tz", city.time_zone), ("format", "onlycomma"), ("missing", "M"),
            ("report_type", "3"), ("report_type", "4"),
        ]
        response = get(IEM_URL, params)
        frames.append(pd.read_csv(io.StringIO(response.text), dtype=str, keep_default_na=False))
        chunk_start = chunk_end
        if chunk_start < end_exclusive:
            time.sleep(2)  # Iowa asks clients not to request data rapidly.
    metar = pd.concat(frames, ignore_index=True)
    if metar.empty:
        raise RuntimeError(f"no airport reports returned for {city.code} {start}..{end_exclusive}")
    metar["valid"] = pd.to_datetime(metar["valid"])
    for column in ("tmpf", "sknt", "mslp", "relh"):
        metar[column] = pd.to_numeric(metar[column].replace("M", np.nan), errors="coerce")
    metar["wxcodes"] = metar["wxcodes"].replace("M", "")
    return metar.drop_duplicates(subset=["valid"]).sort_values("valid").reset_index(drop=True)


def is_rain(codes):
    """True for rain, drizzle, showers or thunderstorm rain; exclude vicinity/recent."""
    for token in str(codes).split():
        token = token.lstrip("+-")
        if token.startswith("VC") or token.startswith("RE"):
            continue
        if "RA" in token or "DZ" in token or token == "SH":
            return True
    return False


def station_daily(metar, unit):
    """Aggregate local-day targets and same-day-up-to-18:00 input observations."""
    m = metar.copy()
    m["tmp"] = m["tmpf"] if unit == "F" else ((m["tmpf"] - 32) * 5 / 9).round(1)
    m["date"] = m["valid"].dt.normalize()
    m["hour"] = m["valid"].dt.hour
    m["rain"] = m["wxcodes"].map(is_rain)
    m["early"] = (m["valid"] - m["date"]) <= pd.Timedelta(hours=CUTOFF_HOUR)

    # Temperature and rain use the Phase 6 definitions exactly.
    temperatures = m.dropna(subset=["tmp"])
    full = temperatures.groupby("date").agg(high=("tmp", "max"), low=("tmp", "min"), n_hours=("hour", "nunique"))
    full.loc[full["n_hours"] < MIN_HOURS_DAY, ["high", "low"]] = np.nan
    reported = m.groupby("date").agg(rain_reported=("rain", "max"), n_rep=("hour", "nunique"))
    reported["rain_reported"] = reported["rain_reported"].astype(float)
    reported.loc[reported["n_rep"] < MIN_HOURS_DAY, "rain_reported"] = np.nan
    early = m[m["early"]]
    early_temp = early.dropna(subset=["tmp"])
    early_temperature = early_temp.groupby("date").agg(
        high_by18=("tmp", "max"), low_by18=("tmp", "min"), temp_at18=("tmp", "last"), n_e=("hour", "nunique"))
    early_temperature.loc[early_temperature["n_e"] < MIN_HOURS_EARLY,
                          ["high_by18", "low_by18", "temp_at18"]] = np.nan
    early_rain = early.groupby("date").agg(rain_by18=("rain", "max"), n_er=("hour", "nunique"))
    early_rain["rain_by18"] = early_rain["rain_by18"].astype(float)
    early_rain.loc[early_rain["n_er"] < MIN_HOURS_EARLY, "rain_by18"] = np.nan
    pieces = [full[["high", "low"]], reported[["rain_reported"]],
              early_temperature[["high_by18", "low_by18", "temp_at18"]], early_rain[["rain_by18"]]]

    # Wind, pressure and humidity use the Phase 7 definitions exactly.
    for question, (source, _forecast, aggregation) in WEATHER_QUESTIONS.items():
        values = m.dropna(subset=[source])
        daily = values.groupby("date").agg(**{question: (source, aggregation), f"n_{question}": ("hour", "nunique")})
        daily.loc[daily[f"n_{question}"] < MIN_HOURS_DAY, question] = np.nan
        before_cutoff = values[values["early"]]
        partial = before_cutoff.groupby("date").agg(
            **{f"obs_{question}": (source, aggregation), f"n_early_{question}": ("hour", "nunique")})
        partial.loc[partial[f"n_early_{question}"] < MIN_HOURS_EARLY, f"obs_{question}"] = np.nan
        pieces.extend([daily[[question]], partial[[f"obs_{question}"]]])
    result = pd.concat(pieces, axis=1)
    result.index.name = "date"
    return result


def fetch_forecast(city: City, model_key: str, start: date, end: date):
    """Build all daily forecast features for one weather-service model."""
    model = MODELS[model_key]
    weather_variables = ",".join(
        f"{forecast}_previous_day{offset}" for _q, (_s, forecast, _a) in WEATHER_QUESTIONS.items() for offset in (1, 2))
    hourly = (
        "temperature_2m_previous_day1,temperature_2m_previous_day2,"
        "precipitation_previous_day1,precipitation_previous_day2," + weather_variables
    )
    response = get(FORECAST_URL, {
        "latitude": city.lat, "longitude": city.lon, "models": model["api"],
        "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "UTC",
        "wind_speed_unit": "kmh", "hourly": hourly,
    })
    h = pd.DataFrame(response.json()["hourly"])
    if h.empty:
        raise RuntimeError(f"no {model_key} forecast hours for {city.code}")
    valid_utc = pd.to_datetime(h["time"]).dt.tz_localize("UTC")
    local = valid_utc.dt.tz_convert(city.time_zone)
    local_day = local.dt.tz_localize(None).dt.normalize()
    cutoff = cutoff_utc(local_day, city.time_zone)
    initialisation = (valid_utc - pd.Timedelta(hours=24)).dt.floor("6h")
    day1_ok = (initialisation + pd.Timedelta(hours=model["delay_h"])) <= cutoff

    t1, t2 = h["temperature_2m_previous_day1"], h["temperature_2m_previous_day2"]
    p1, p2 = h["precipitation_previous_day1"], h["precipitation_previous_day2"]
    use1 = day1_ok & t1.notna()
    frame = pd.DataFrame({
        "date": local_day,
        "temp": np.where(use1, t1, t2),
        "prec": np.where(day1_ok & p1.notna(), p1, p2),
    })
    if city.unit == "F":
        frame["temp"] = frame["temp"] * 9 / 5 + 32
    for question, (_source, forecast, _aggregation) in WEATHER_QUESTIONS.items():
        v1, v2 = h[f"{forecast}_previous_day1"], h[f"{forecast}_previous_day2"]
        chosen = np.where(day1_ok & v1.notna(), v1, v2).astype(float)
        if question == "wind_max":
            chosen *= 0.539957  # Open-Meteo km/h to airport-report knots.
        frame[question] = chosen

    aggregations = {
        "hi": ("temp", "max"), "lo": ("temp", "min"), "n_temp": ("temp", "count"),
        "pr": ("prec", "sum"), "wet": ("prec", lambda s: float((s >= 0.1).sum())), "n_prec": ("prec", "count"),
    }
    for question, (_source, _forecast, aggregation) in WEATHER_QUESTIONS.items():
        aggregations[question] = (question, aggregation)
        aggregations[f"n_{question}"] = (question, "count")
    grouped = frame.groupby("date").agg(**aggregations)
    grouped.loc[grouped["n_temp"] < 22, ["hi", "lo"]] = np.nan
    grouped.loc[grouped["n_prec"] < 22, ["pr", "wet"]] = np.nan
    for question in WEATHER_QUESTIONS:
        grouped.loc[grouped[f"n_{question}"] < 22, question] = np.nan
    grouped = grouped.rename(columns={
        "hi": f"fc_high_{model_key}", "lo": f"fc_low_{model_key}",
        "pr": f"fc_precip_{model_key}", "wet": f"fc_wet_hours_{model_key}",
        **{q: f"fc_{q}_{model_key}" for q in WEATHER_QUESTIONS},
    })
    return grouped.drop(columns=["n_temp", "n_prec", *[f"n_{q}" for q in WEATHER_QUESTIONS]])


def build_inputs(city: City, first_day: date, last_day: date, metar=None, training=False):
    """Return ({'temperature': X, 'weather': X}, station_truth) for inclusive local days.

    Daily prediction pads UTC forecast dates around local days. Training uses the
    notebooks' exact date bounds. Feature order is preserved inside every artifact.
    """
    days = pd.date_range(first_day, last_day, freq="D")
    if metar is None:
        metar = fetch_metar(city, first_day - timedelta(days=2), last_day)
    daily = station_daily(metar, city.unit)
    truth = daily.reindex(days)

    temperature_previous = daily[["high_by18", "low_by18", "temp_at18", "rain_by18"]].shift(1, freq="D").reindex(days)
    temperature_previous.columns = ["obs_high_by18", "obs_low_by18", "obs_temp_at18", "obs_rain_by18"]
    weather_previous = daily[[f"obs_{q}" for q in WEATHER_QUESTIONS]].shift(1, freq="D").reindex(days)

    if training:
        forecast_start, forecast_end = first_day, last_day
    else:
        forecast_start, forecast_end = first_day - timedelta(days=1), last_day + timedelta(days=1)
    forecasts = []
    for model_key in MODELS:
        forecasts.append(fetch_forecast(city, model_key, forecast_start, forecast_end))
        time.sleep(0.25)
    joined = pd.concat(forecasts, axis=1).reindex(days)

    temperature_columns = [f"fc_{field}_{model}" for model in MODELS
                           for field in ("high", "low", "precip", "wet_hours")]
    weather_columns = [f"fc_{q}_{model}" for model in MODELS for q in WEATHER_QUESTIONS]
    temperature = joined[temperature_columns].join(temperature_previous)
    weather = joined[weather_columns].join(weather_previous)
    for question in ("high", "low"):
        columns = [f"fc_{question}_{model}" for model in MODELS]
        temperature[f"fc_{question}_mean"] = temperature[columns].mean(axis=1)
        temperature[f"fc_{question}_spread"] = temperature[columns].std(axis=1)
    temperature["day_of_year"] = temperature.index.dayofyear
    for question in WEATHER_QUESTIONS:
        columns = [f"fc_{question}_{model}" for model in MODELS]
        weather[f"fc_{question}_mean"] = weather[columns].mean(axis=1)
        weather[f"fc_{question}_spread"] = weather[columns].std(axis=1)
    weather["day_of_year"] = weather.index.dayofyear
    return {"temperature": temperature, "weather": weather}, truth
