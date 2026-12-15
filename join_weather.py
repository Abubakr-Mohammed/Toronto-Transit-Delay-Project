"""
join_weather.py
---------------
Weekend 1, Day 2 of the transit-delay project: download hourly Toronto
weather and join it onto the cleaned TTC delay incidents.

WHAT THIS SCRIPT DOES, STEP BY STEP
-----------------------------------
1. Downloads hourly weather for Toronto from the Open-Meteo Archive API
   (free, no API key needed) for Jan 1, 2024 to Oct 31, 2026 -- the same
   date range as the delay data. Variables: temperature, precipitation,
   snowfall, wind speed, humidity, and the WMO weather code (a number
   that describes conditions: clear, rain, snow, thunderstorm, ...).
   The raw weather is saved to data/raw/toronto_weather_hourly.csv so
   you never have to download it twice.
2. Loads the cleaned incidents from data/processed/ttc_delays_clean.csv
   (the output of clean_ttc_data.py).
3. Joins the weather onto each incident by matching the incident's
   date + hour to the weather row for that same hour. So an incident
   at 2025-01-15 08:24 gets the weather recorded for 08:00 that day.
   Hourly is the right resolution: weather does not change minute to
   minute, and the delay data is not precise enough to justify more.
4. Adds a few friendly columns derived from the raw weather:
     - is_snowing / is_raining: simple yes/no flags
     - weather_group: clear / partly cloudy / overcast / rain / snow,
       decoded from the WMO weather code
5. Saves the joined file as data/processed/ttc_delays_weather.csv and
   prints checks: join coverage (should be 100%), and a first look at
   the signal -- mean delay when it is snowing vs when it is not.

HOW TO RUN IT
-------------
Run from your repo root, after clean_ttc_data.py:
    python join_weather.py
It needs pandas and requests:
    pip install pandas requests

NOTES
-----
- Toronto coordinates used: 43.65, -79.38 (downtown). One location is
  enough -- the subway network is small compared with weather systems.
- Timezone is America/Toronto, matching the delay timestamps, including
  daylight-saving shifts. If the timezone were wrong, every join would
  be off by an hour and the weather signal would smear out.
- The join is a LEFT join: every incident is kept, even if its hour
  has no weather row. The coverage check at the end tells you if any
  hours were missing.
"""

import json
from pathlib import Path

import pandas as pd
import requests

# --- Paths -------------------------------------------------------------------
# Same convention as the earlier scripts: paths relative to this file, so
# the script works from any clone of the repo.
REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

CLEAN_FILE = PROCESSED_DIR / "ttc_delays_clean.csv"
WEATHER_FILE = RAW_DIR / "toronto_weather_hourly.csv"
OUT_FILE = PROCESSED_DIR / "ttc_delays_weather.csv"

# --- Weather download settings ------------------------------------------------
# Open-Meteo's archive endpoint serves historical (reanalysis) weather.
# No key, no account. Docs: https://open-meteo.com/en/docs/historical-weather-api
API_URL = "https://archive-api.open-meteo.com/v1/archive"
PARAMS = {
    "latitude": 43.65,          # downtown Toronto
    "longitude": -79.38,
    "start_date": "2024-01-01",  # match the delay data range
    "end_date": "2026-10-31",
    "hourly": ",".join(
        [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "snowfall",
            "weather_code",
            "wind_speed_10m",
        ]
    ),
    "timezone": "America/Toronto",
}

# WMO weather codes -> plain-English groups. The API returns a numeric code
# per hour; these are the standard WMO meanings, collapsed into five groups
# that are useful as model features. (Codes not listed, like fog, fall into
# "other".)
WEATHER_GROUPS = {
    0: "clear",
    1: "partly cloudy",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "fog",
    51: "rain",  # drizzle
    53: "rain",
    55: "rain",
    61: "rain",
    63: "rain",
    65: "rain",
    71: "snow",
    73: "snow",
    75: "snow",
    77: "snow",
    80: "rain",  # rain showers
    81: "rain",
    82: "rain",
    85: "snow",  # snow showers
    86: "snow",
    95: "thunderstorm",
    96: "thunderstorm",
    99: "thunderstorm",
}


def download_weather() -> pd.DataFrame:
    """Download hourly Toronto weather from Open-Meteo and cache it to disk.

    If the cached CSV already exists, load that instead of hitting the API
    again -- downloads should be reproducible, and re-running the script
    should not depend on the network.
    """
    if WEATHER_FILE.exists():
        print(f"Using cached weather file: {WEATHER_FILE}")
        return pd.read_csv(WEATHER_FILE, parse_dates=["time"])

    print("Downloading hourly Toronto weather from Open-Meteo...")
    response = requests.get(API_URL, params=PARAMS, timeout=120)
    response.raise_for_status()  # fail loudly on HTTP errors
    payload = response.json()

    # The API returns parallel arrays: one list of timestamps and one list
    # per variable, all the same length. pandas turns that dict straight
    # into a DataFrame with one row per hour.
    weather = pd.DataFrame(payload["hourly"])
    weather["time"] = pd.to_datetime(weather["time"])

    # Rename to short, friendly column names for the rest of the project.
    weather = weather.rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humidity_pct",
            "precipitation": "precip_mm",
            "snowfall": "snowfall_cm",
            "weather_code": "weather_code",
            "wind_speed_10m": "wind_kmh",
        }
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    weather.to_csv(WEATHER_FILE, index=False)
    print(f"Saved {len(weather):,} hourly rows to {WEATHER_FILE}")
    return weather


def main() -> None:
    weather = download_weather()
    print(f"Weather rows: {len(weather):,} "
          f"({weather['time'].min()} to {weather['time'].max()})")

    # --- Load the cleaned incidents -------------------------------------------
    delays = pd.read_csv(CLEAN_FILE, parse_dates=["datetime"])
    print(f"Cleaned incidents: {len(delays):,}")

    # --- Join on date + hour ---------------------------------------------------
    # Floor each incident's timestamp to the hour (08:24 -> 08:00) so it
    # matches the weather timestamp exactly, then merge. how="left" keeps
    # every incident even if its hour is missing from the weather data --
    # the coverage check below will tell us if that happened.
    delays["hour"] = delays["datetime"].dt.floor("h")
    joined = delays.merge(weather, left_on="hour", right_on="time", how="left")
    joined = joined.drop(columns=["hour", "time"])

    # --- Derived weather columns ------------------------------------------------
    # Simple flags and a readable group label. Tree models can use the raw
    # numbers, but flags like is_snowing are easy to explain in the README
    # and in interviews.
    joined["is_snowing"] = joined["snowfall_cm"] > 0
    joined["is_raining"] = (joined["precip_mm"] > 0) & ~joined["is_snowing"]
    joined["weather_group"] = (
        joined["weather_code"].map(WEATHER_GROUPS).fillna("other")
    )

    # --- Save ---------------------------------------------------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_csv(OUT_FILE, index=False)
    print(f"\nSaved joined file: {OUT_FILE} ({len(joined):,} rows)")

    # --- Checks -------------------------------------------------------------------
    # Coverage: every incident should have found its hour's weather. If this
    # is below 100%, the weather range does not cover the delay range.
    covered = joined["temp_c"].notna().mean() * 100
    print("\n--- Checks ---")
    print(f"Join coverage: {covered:.1f}% of incidents matched to weather")

    # First look at the signal: does weather actually matter for delays?
    # This is the hypothesis the whole project is testing, so check it
    # before building any model.
    print("\nMean delay by weather group:")
    print(
        joined.groupby("weather_group")["Min Delay"]
        .agg(["count", "mean"])
        .round(2)
        .sort_values("mean", ascending=False)
    )
    snow = joined.loc[joined["is_snowing"], "Min Delay"].mean()
    no_snow = joined.loc[~joined["is_snowing"], "Min Delay"].mean()
    print(f"\nMean delay when snowing:    {snow:.2f} min")
    print(f"Mean delay when not snowing: {no_snow:.2f} min")


if __name__ == "__main__":
    main()
