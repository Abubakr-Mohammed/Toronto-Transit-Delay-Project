"""
build_events.py
---------------
Weekend 2, Day 1 of the transit-delay project: build a Toronto events
calendar and join it onto the weather-joined TTC delay incidents.

WHAT THIS SCRIPT DOES, STEP BY STEP
-----------------------------------
1. Downloads league home-game schedules from official public APIs
   (no key needed):
     - MLB Stats API  -> Toronto Blue Jays home games (Rogers Centre)
     - NHL API        -> Toronto Maple Leafs home games (Scotiabank Arena)
     - ESPN site API  -> Toronto Raptors (Scotiabank Arena)
     - ESPN site API  -> Toronto FC (BMO Field)
   Only home games count: an away game does not put crowds on the TTC.
2. Adds events that have no API, from a hand-verified list inside this
   script: stadium concerts (Rogers Centre / Rogers Stadium), the six
   FIFA World Cup 2026 matches in Toronto, and festival days (CNE,
   TIFF, Pride, Caribana, Nuit Blanche). Every row records its source,
   so the calendar is auditable -- never build this from memory.
3. Saves the calendar as data/raw/toronto_events.csv (one row per
   event, festivals expanded to one row per day).
4. Joins it onto data/processed/ttc_delays_weather.csv. Each incident
   gets flags:
     - is_event_day:  any event that calendar day
     - is_event_hour: incident time falls inside an event window,
                      defined as 2 hours before start to 1 hour after
                      the event ends (crowds arrive early, leave late)
     - event category flags (sports / concert / festival) and venue
       proximity flags (near Union Station, Line 1, Line 2)
5. Saves data/processed/ttc_delays_weather_events.csv and prints the
   first signal check: mean delay in event hours vs off-event hours.

HOW TO RUN IT
-------------
Run from your repo root, after join_weather.py:
    python build_events.py
It needs pandas and requests:
    pip install pandas requests

NOTES
-----
- Some concert start times are marked estimated (a 19:00 placeholder
  where only the date was published). The join window is wide enough
  that a 30-60 minute error does not change the result.
- Expected result, from an earlier run: events are essentially null.
  Event hours average about the same delay as off-event hours. That is
  a real finding, not a failure -- this data measures how long an
  incident lasts once logged, not how crowded the train was.
"""

import csv
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# --- Paths -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

EVENTS_FILE = RAW_DIR / "toronto_events.csv"
WEATHER_JOINED_FILE = PROCESSED_DIR / "ttc_delays_weather.csv"
OUT_FILE = PROCESSED_DIR / "ttc_delays_weather_events.csv"

TORONTO = ZoneInfo("America/Toronto")
START, END = "2024-01-01", "2026-10-31"  # match the delay data range

# Venue proximity: (served by Line 1, served by Line 2, near Union Station).
# A game at Rogers Centre loads Union Station; a game at BMO Field loads
# streetcars and GO, not the subway -- so venue matters, not just "event".
VENUE_FLAGS = {
    "Rogers Centre": (1, 1, 1),
    "Scotiabank Arena": (1, 1, 1),
    "Rogers Stadium": (1, 0, 0),       # Downsview Park station, Line 1
    "BMO Field": (0, 0, 0),            # Exhibition GO / streetcar, no subway
    "Exhibition Place": (0, 0, 0),
    "Downtown Toronto (TIFF venues)": (1, 1, 0),
    "Church-Wellesley Village": (1, 0, 0),
    "Citywide (Nuit Blanche)": (1, 1, 0),
}

rows = []


def add(dt, start, duration_hours, name, venue, category, crowd, source,
        notes="", estimated=0):
    """Append one event row. Every row carries its source."""
    line1, line2, union = VENUE_FLAGS[venue]
    rows.append(
        dict(
            date=dt.isoformat() if hasattr(dt, "isoformat") else dt,
            start_time_local=start,
            duration_hours=duration_hours,
            event_name=name,
            venue=venue,
            category=category,
            expected_crowd=crowd,
            source=source,
            notes=notes,
            start_time_estimated=estimated,
            line1_served=line1,
            line2_served=line2,
            near_union_station=union,
        )
    )


def to_toronto(iso_utc):
    """Convert an API timestamp (UTC) to Toronto local time."""
    return datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).astimezone(TORONTO)


# --- Step 1: league home games from official APIs -----------------------------

def fetch_blue_jays():
    """MLB Stats API. The schedule endpoint ignores the team filter and
    caps a range at one season, so fetch per season and filter home
    regular-season games client-side (spring training and playoffs
    would otherwise inflate the count)."""
    total = 0
    for season in (2024, 2025, 2026):
        url = f"https://statsapi.mlb.com/api/v1/schedule?sportId=1&season={season}&team=141"
        payload = requests.get(url, timeout=60).json()
        for day in payload.get("dates", []):
            for game in day.get("games", []):
                if game["teams"]["home"]["team"]["id"] != 141:
                    continue
                if game.get("gameType") != "R":  # regular season only
                    continue
                if game["status"].get("abstractGameState") != "Final":
                    continue
                start = to_toronto(game["gameDate"])
                if not (START <= start.date().isoformat() <= END):
                    continue
                add(start.date(), start.strftime("%H:%M"), 3.0,
                    f"Toronto Blue Jays vs {game['teams']['away']['team']['name']} (MLB)",
                    "Rogers Centre", "sports", "39150 (venue capacity, approx.)",
                    "MLB Stats API (statsapi.mlb.com), team 141, regular season, home games only")
                total += 1
    print(f"Blue Jays home games: {total}")


def fetch_maple_leafs():
    """NHL API, one call per season (preseason, regular season, playoffs)."""
    total = 0
    game_types = {1: "preseason", 2: "regular season", 3: "playoffs"}
    for season in ("20232024", "20242025", "20252026", "20262027"):
        url = f"https://api-web.nhle.com/v1/club-schedule-season/TOR/{season}"
        payload = requests.get(url, timeout=60).json()
        for game in payload.get("games", []):
            if game["homeTeam"]["abbrev"] != "TOR":
                continue
            if game.get("gameState") not in ("OFF", "FINAL"):
                continue
            start = to_toronto(game["startTimeUTC"])
            if not (START <= start.date().isoformat() <= END):
                continue
            opponent = game["awayTeam"].get("commonName") or game["awayTeam"].get("name")
            if isinstance(opponent, dict):  # localised names, e.g. {"default": "Sharks"}
                opponent = opponent.get("default", str(opponent))
            add(start.date(), start.strftime("%H:%M"), 2.75,
                f"Toronto Maple Leafs vs {opponent} (NHL {game_types.get(game['gameType'], 'game')})",
                "Scotiabank Arena", "sports", "18819 (venue capacity, hockey, approx.)",
                f"NHL API (api-web.nhle.com), club-schedule-season TOR {season}")
            total += 1
    print(f"Maple Leafs home games: {total}")


def fetch_espn_team(sport, league, team_slug, seasons, team_label, venue,
                    crowd, duration_hours, source):
    """ESPN site API schedule for one team; keep home games in range."""
    total = 0
    for season in seasons:
        url = (f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}"
               f"/teams/{team_slug}/schedule?season={season}")
        payload = requests.get(url, timeout=60).json()
        for event in payload.get("events", []):
            competitors = event["competitions"][0]["competitors"]
            home = [c for c in competitors if c.get("homeAway") == "home"]
            away = [c for c in competitors if c.get("homeAway") == "away"]
            if not home or home[0]["team"].get("abbreviation") not in ("TOR", "TFC"):
                continue
            start = to_toronto(event["date"])
            if not (START <= start.date().isoformat() <= END):
                continue
            opponent = away[0]["team"].get("displayName", "")
            add(start.date(), start.strftime("%H:%M"), duration_hours,
                f"{team_label} vs {opponent} ({league.upper()})",
                venue, "sports", crowd, source)
            total += 1
    print(f"{team_label} home games: {total}")


# --- Step 2: hand-verified events with no API ---------------------------------
# Concerts, World Cup matches and festivals. Each entry was verified
# against the source named in its row. Do not extend this list from memory.

def add_concerts():
    # Rogers Centre
    add("2024-08-01", "17:30", 4.0,
        "Green Day with The Smashing Pumpkins, Rancid (Saviors Tour)",
        "Rogers Centre", "concert", "50000 (stadium concert capacity, approx.)",
        "Ticketmaster / Live Nation tour listing", notes="Doors/show 5:30 pm")
    add("2024-08-14", "18:30", 3.5, "P!nk — Summer Carnival 2024",
        "Rogers Centre", "concert", "50000 (stadium concert capacity, approx.)",
        "todotoronto.com summer concerts 2024", notes="Show 6:30 pm")
    for d in ["2024-11-14", "2024-11-15", "2024-11-16",
              "2024-11-21", "2024-11-22", "2024-11-23"]:
        add(d, "18:45", 3.75, "Taylor Swift — The Eras Tour",
            "Rogers Centre", "concert", "40000 (reported ~240,000 over 6 shows)",
            "City of Toronto news release, Oct 31 2024; toronto.ca",
            notes="Gates 4:30 pm, show 6:45 pm")

    # Rogers Stadium (Downsview, Line 1), 2025 season
    rs2025 = [("2025-06-29", "Stray Kids"), ("2025-07-07", "Coldplay"),
              ("2025-07-08", "Coldplay"), ("2025-07-11", "Coldplay"),
              ("2025-07-12", "Coldplay"), ("2025-07-22", "BLACKPINK"),
              ("2025-07-23", "BLACKPINK"), ("2025-08-19", "Chris Brown"),
              ("2025-08-20", "Chris Brown"), ("2025-08-24", "Oasis"),
              ("2025-08-25", "Oasis"), ("2025-09-03", "System of a Down & Deftones"),
              ("2025-09-05", "System of a Down & Deftones"), ("2025-09-10", "Hozier")]
    for d, artist in rs2025:
        add(d, "19:30" if artist == "Oasis" else "19:00", 3.5,
            f"{artist} — Rogers Stadium", "Rogers Stadium", "concert",
            "50000 (venue capacity)",
            "Pollstar, Jul 8 2025 (Live Nation Canada listing all 14 shows)",
            estimated=0 if artist == "Oasis" else 1)

    # Rogers Stadium, 2026 season
    rs2026 = [("2026-05-23", "Bruno Mars", "19:00", 1), ("2026-05-24", "Bruno Mars", "19:00", 1),
              ("2026-05-27", "Bruno Mars", "19:00", 1), ("2026-05-28", "Bruno Mars", "19:00", 1),
              ("2026-05-30", "Bruno Mars", "19:00", 1), ("2026-06-05", "Luke Combs", "19:00", 1),
              ("2026-06-06", "Luke Combs", "19:00", 1), ("2026-06-13", "Mumford & Sons", "19:00", 1),
              ("2026-06-16", "Post Malone", "19:00", 1), ("2026-06-28", "Noah Kahan", "18:30", 0),
              ("2026-07-29", "Karol G", "19:00", 0), ("2026-08-04", "Foo Fighters", "17:30", 0),
              ("2026-08-05", "Guns N' Roses", "19:00", 1), ("2026-08-06", "Chris Stapleton", "19:00", 1),
              ("2026-08-11", "Usher & Chris Brown", "19:00", 1),
              ("2026-08-12", "Usher & Chris Brown", "19:00", 1),
              ("2026-08-22", "BTS — ARIRANG World Tour", "20:00", 0),
              ("2026-08-23", "BTS — ARIRANG World Tour", "20:00", 0),
              ("2026-09-01", "Chris Stapleton", "19:00", 1),
              ("2026-09-16", "AC/DC", "19:00", 1)]
    for d, artist, start, estimated in rs2026:
        add(d, start, 3.5, f"{artist} — Rogers Stadium", "Rogers Stadium",
            "concert", "50000 (venue capacity)",
            "yzd.ca Rogers Stadium events page (venue operator)",
            estimated=estimated)


def add_world_cup():
    matches = [
        ("2026-06-12", "15:00", "FIFA World Cup: Canada vs Bosnia and Herzegovina (Group B)"),
        ("2026-06-17", "19:00", "FIFA World Cup: Ghana vs Panama (Group L)"),
        ("2026-06-20", "16:00", "FIFA World Cup: Germany vs Ivory Coast (Group E)"),
        ("2026-06-23", "19:00", "FIFA World Cup: Panama vs Croatia (Group L)"),
        ("2026-06-26", "15:00", "FIFA World Cup: Senegal vs Iraq (Group I)"),
        ("2026-07-02", "19:00", "FIFA World Cup: Round of 32 — Group K runner-up vs Group L runner-up"),
    ]
    for d, start, name in matches:
        add(d, start, 2.5, name, "BMO Field", "sports",
            "45736 (expanded World Cup capacity)",
            "FIFA official match schedule via CBC",
            notes="Venue branded 'Toronto Stadium' during the tournament")


def daterange(first, last):
    day = first
    while day <= last:
        yield day
        day += timedelta(days=1)


def add_festivals():
    """Festivals are expanded to one row per day, so every festival day
    counts as an event day in the join."""
    # CNE — 18 days each year, gates 10 a.m.
    for first, last, year in [(date(2024, 8, 16), date(2024, 9, 2), 2024),
                              (date(2025, 8, 15), date(2025, 9, 1), 2025),
                              (date(2026, 8, 21), date(2026, 9, 7), 2026)]:
        for d in daterange(first, last):
            add(d, "10:00", 12.0, f"Canadian National Exhibition (CNE) {year}",
                "Exhibition Place", "festival", "1.4M total over 18 days (2025 reported)",
                "Wikipedia / theex.com / toronto.ca (CNE dates)",
                notes="Gates 10 am; Labour Day closes 5 pm")

    # TIFF — 11 days each year
    for first, last, year in [(date(2024, 9, 5), date(2024, 9, 15), 2024),
                              (date(2025, 9, 4), date(2025, 9, 14), 2025),
                              (date(2026, 9, 10), date(2026, 9, 20), 2026)]:
        for d in daterange(first, last):
            add(d, "10:00", 12.0, f"Toronto International Film Festival (TIFF) {year}",
                "Downtown Toronto (TIFF venues)", "festival",
                "~700,000 total (2024 reported)", "Wikipedia / tiff.net (TIFF dates)",
                notes="Screenings run morning to late evening")

    # Pride Toronto festival weekend
    for first, last, year in [(date(2024, 6, 28), date(2024, 6, 30), 2024),
                              (date(2025, 6, 27), date(2025, 6, 29), 2025),
                              (date(2026, 6, 25), date(2026, 6, 28), 2026)]:
        for d in daterange(first, last):
            add(d, "12:00", 11.0, f"Pride Toronto Festival Weekend {year}",
                "Church-Wellesley Village", "festival",
                "up to 3M total across weekend (organiser estimate)",
                "pridetoronto.com / toronto.ca (Pride dates)",
                notes="Street fair + marches; Pride Parade on the Sunday")

    # Toronto Caribbean Carnival (Caribana) — festival weekend
    for first, last, parade, year in [(date(2024, 8, 1), date(2024, 8, 5), date(2024, 8, 3), 2024),
                                      (date(2025, 7, 31), date(2025, 8, 4), date(2025, 8, 2), 2025),
                                      (date(2026, 7, 30), date(2026, 8, 3), date(2026, 8, 1), 2026)]:
        for d in daterange(first, last):
            if d == parade:
                add(d, "08:00", 12.0,
                    f"Toronto Caribbean Carnival (Caribana) — Grand Parade {year}",
                    "Exhibition Place", "festival",
                    "1.3M total over festival weekend (reported)",
                    "torontocarnival.ca / Destination Toronto (Caribana dates)",
                    notes="Grand Parade, Lakeshore Blvd, 8 am-8 pm")
            else:
                add(d, "12:00", 11.0, f"Toronto Caribbean Carnival (Caribana) {year}",
                    "Exhibition Place", "festival",
                    "1.3M total over festival weekend (reported)",
                    "torontocarnival.ca / Destination Toronto (Caribana dates)",
                    notes="Festival weekend")

    # Nuit Blanche — one night, 7 p.m. to 7 a.m.
    for d, year in [(date(2024, 10, 5), 2024), (date(2025, 10, 4), 2025),
                    (date(2026, 10, 3), 2026)]:
        add(d, "19:00", 12.0, f"Nuit Blanche Toronto {year}",
            "Citywide (Nuit Blanche)", "festival", "~1M total (2024 reported)",
            "toronto.ca (Nuit Blanche dates)",
            notes="7 pm Sat to 7 am Sun; window spans midnight")


# --- Step 3 + 4: save the calendar and join it --------------------------------

def build_calendar() -> pd.DataFrame:
    fetch_blue_jays()
    fetch_maple_leafs()
    fetch_espn_team("basketball", "nba", "tor", (2024, 2025, 2026, 2027),
                    "Toronto Raptors", "Scotiabank Arena",
                    "19800 (venue capacity, basketball, approx.)", 2.5,
                    "ESPN site API, NBA Toronto Raptors schedule")
    fetch_espn_team("soccer", "usa.1", "7318", (2024, 2025, 2026),
                    "Toronto FC", "BMO Field",
                    "28180 (venue capacity, approx.)", 2.0,
                    "ESPN site API, MLS Toronto FC schedule (team 7318)")
    add_concerts()
    add_world_cup()
    add_festivals()

    events = pd.DataFrame(rows).sort_values(["date", "start_time_local"])
    events = events.reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    events.to_csv(EVENTS_FILE, index=False)
    print(f"\nSaved {len(events):,} events to {EVENTS_FILE}")
    print(events["category"].value_counts().to_dict())
    print(f"Unique event days: {events['date'].nunique()}")
    return events


def join_events(events: pd.DataFrame) -> pd.DataFrame:
    delays = pd.read_csv(WEATHER_JOINED_FILE, parse_dates=["datetime"])
    print(f"\nWeather-joined incidents: {len(delays):,}")

    # Event window: 2 hours before start to 1 hour after the event ends.
    # Crowds arrive early and leave in a surge, so the window is wider
    # than the event itself.
    events = events.copy()
    events["window_start"] = pd.to_datetime(
        events["date"] + " " + events["start_time_local"]
    ) - pd.Timedelta(hours=2)
    events["window_end"] = (
        pd.to_datetime(events["date"] + " " + events["start_time_local"])
        + pd.to_timedelta(events["duration_hours"], unit="h")
        + pd.Timedelta(hours=1)
    )

    # For speed, group windows by calendar date: an incident only needs
    # checking against events on its own date (plus the previous date,
    # for late-night windows that cross midnight, like Nuit Blanche).
    by_date = {}
    for _, event in events.iterrows():
        by_date.setdefault(event["date"], []).append(event)

    event_days = set(events["date"])

    def flags_for(moment):
        """Return event flags for one incident timestamp."""
        day = moment.date().isoformat()
        previous = (moment.date() - timedelta(days=1)).isoformat()
        result = dict(
            is_event_day=day in event_days,
            is_event_hour=False,
            event_sports=False,
            event_concert=False,
            event_festival=False,
            event_near_union=False,
            event_line1=False,
            event_line2=False,
        )
        for candidate_day in (previous, day):
            for event in by_date.get(candidate_day, []):
                if event["window_start"] <= moment <= event["window_end"]:
                    result["is_event_hour"] = True
                    result[f"event_{event['category']}"] = True
                    result["event_near_union"] |= bool(event["near_union_station"])
                    result["event_line1"] |= bool(event["line1_served"])
                    result["event_line2"] |= bool(event["line2_served"])
        return result

    flag_rows = [flags_for(moment) for moment in delays["datetime"]]
    joined = pd.concat([delays, pd.DataFrame(flag_rows)], axis=1)
    return joined


def main() -> None:
    events = build_calendar()
    joined = join_events(events)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joined.to_csv(OUT_FILE, index=False)
    print(f"Saved joined file: {OUT_FILE} ({len(joined):,} rows)")

    # --- First signal check ---------------------------------------------------
    # Before any modelling: do event hours actually look worse?
    print("\n--- Signal check ---")
    for label, mask in [
        ("Event day", joined["is_event_day"]),
        ("Non-event day", ~joined["is_event_day"]),
        ("Event hour", joined["is_event_hour"]),
        ("Off-event hour", ~joined["is_event_hour"]),
    ]:
        subset = joined.loc[mask, "Min Delay"]
        print(f"{label:16s} n={len(subset):6,}  mean delay {subset.mean():.2f} min")

    print("\nMean delay in event hours, by category:")
    for category in ("sports", "concert", "festival"):
        subset = joined.loc[joined[f"event_{category}"], "Min Delay"]
        print(f"  {category:9s} n={len(subset):6,}  mean delay {subset.mean():.2f} min")

    union = joined.loc[joined["event_near_union"], "Min Delay"]
    print(f"\nEvent hours near Union Station: n={len(union):,}  "
          f"mean delay {union.mean():.2f} min")


if __name__ == "__main__":
    main()
