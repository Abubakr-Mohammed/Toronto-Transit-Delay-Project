import re
import sys
from pathlib import Path

import pandas as pd

# A delay longer than this (minutes) cannot be real: the TTC does not log a
# single 3+ hour subway delay, and the file's worst entries (up to 900 min)
# are typos. 34 rows sit above this line.
MAX_PLAUSIBLE_DELAY_MIN = 180

INPUT_DEFAULT = Path("data/raw/ttc_delays_combined.csv")
OUTPUT_DEFAULT = Path("data/processed/ttc_delays_clean.csv")

# ---------------------------------------------------------------------------
# Station cleaning
# ---------------------------------------------------------------------------
# "VAUGHAN MC" is the TTC's own abbreviation for Vaughan Metropolitan Centre,
# the Line 1 terminus. Expand it so it matches the full name.
VAUGHAN_MC = re.compile(r"\bVAUGHAN MC\b")

# Sheppard-Yonge appears with hyphens, spaces, and "SHEPPARD YONGE".
SHEPPARD_YONGE = re.compile(r"SHEPPARD[\s\-]+YONGE")

# A trailing line tag: "KENNEDY BD", "FINCH YU", "DON MILLS SHP".
TRAILING_LINE_TAG = re.compile(r"\s+(BD|YU|YUS|SHP|SRT)\s*$")

# A trailing " STATION" or " STN", and anything in brackets after the name,
# e.g. "BLOOR STATION (APPROACH)".
TRAILING_STATION = re.compile(r"\s+STATION\s*(\(.*\))?\s*$")
TRAILING_STN = re.compile(r"\s+STN\s*$")


def clean_station(raw: str) -> str:
    """Turn one raw station string into a standard station name."""
    if pd.isna(raw):
        return raw
    name = str(raw).upper().strip()
    name = re.sub(r"\s+", " ", name)          # collapse repeated spaces
    name = TRAILING_STATION.sub("", name)     # "BLOOR STATION" -> "BLOOR"
    name = TRAILING_STN.sub("", name)         # "... STN" -> "..."
    name = TRAILING_LINE_TAG.sub("", name)    # "KENNEDY BD" -> "KENNEDY"
    name = VAUGHAN_MC.sub("VAUGHAN METROPOLITAN CENTRE", name)
    name = SHEPPARD_YONGE.sub("SHEPPARD-YONGE", name)
    return name.strip()


# ---------------------------------------------------------------------------
# Line cleaning
# ---------------------------------------------------------------------------
# The TTC's subway lines, by the codes the raw data actually uses:
#   YU / YUS  -> Line 1 (Yonge-University)
#   BD        -> Line 2 (Bloor-Danforth)
#   SRT       -> Line 3 (Scarborough RT, closed 2023 but still in old rows)
#   SHP/SHEP  -> Line 4 (Sheppard)
LINE_CODES = {"YU": 1, "YUS": 1, "BD": 2, "SRT": 3, "SHP": 4, "SHEP": 4}

LINE_WORDS = {
    "YONGE": 1,
    "YONGE-UNIVERSITY": 1,
    "BLOOR": 2,
    "BLOOR-DANFORTH": 2,
    "SCARBOROUGH": 3,
    "SHEPPARD": 4,
}


def clean_line(raw) -> str | None:
    """Map one raw Line value to 'Line 1', 'Line 2', 'Line 1/2', ... or None.

    Returns None (missing) for values that are not a subway line at all,
    such as bus route numbers ("109 RANEE") or control-room labels
    ("TRANSIT CONTROL"). Guessing a line for those would invent data.
    """
    if pd.isna(raw):
        return None
    text = str(raw).upper().strip()

    # "LINE 1", "LINE 2 - BLOOR DANFORTH", "LINE1/2", "BLOOR DANFORTH"
    m = re.search(r"LINE\s*(\d)\s*(?:/\s*(\d))?", text)
    if m:
        nums = [int(m.group(1))]
        if m.group(2):
            nums.append(int(m.group(2)))
        return "/".join(f"Line {n}" for n in sorted(set(nums)))

    # Split on separators and collect the line numbers each token stands for.
    tokens = re.split(r"[\s/&,\-]+", text)
    nums = set()
    for tok in tokens:
        if tok in LINE_CODES:
            nums.add(LINE_CODES[tok])
        elif tok in LINE_WORDS:
            nums.add(LINE_WORDS[tok])
    if nums:
        return "/".join(f"Line {n}" for n in sorted(nums))
    return None


# ---------------------------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_DEFAULT
    output_path = OUTPUT_DEFAULT

    df = pd.read_csv(input_path)
    n_start = len(df)
    stations_before = df["Station"].nunique()
    lines_before = df["Line"].nunique()

    # Timestamps: rebuild from the combined file's datetime column and sort,
    # so the file stays in chronological order after rows are dropped.
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    report = {}

    # 1. Exact duplicates: the same incident logged twice.
    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["exact duplicate rows dropped"] = n_dupes

    # 2. Impossible delays: over 3 hours is a data-entry error (max is 900).
    bad_delay = df["Min Delay"] > MAX_PLAUSIBLE_DELAY_MIN
    report[f"rows dropped (Min Delay > {MAX_PLAUSIBLE_DELAY_MIN} min)"] = int(
        bad_delay.sum()
    )
    df = df.loc[~bad_delay].reset_index(drop=True)

    # Same idea for Min Gap, but keep the row and blank the bad value.
    bad_gap = df["Min Gap"] > MAX_PLAUSIBLE_DELAY_MIN
    report[f"Min Gap values blanked (> {MAX_PLAUSIBLE_DELAY_MIN} min)"] = int(
        bad_gap.sum()
    )
    df.loc[bad_gap, "Min Gap"] = pd.NA

    # 3. Standardise station names (see clean_station above).
    df["Station"] = df["Station"].map(clean_station)
    stations_after = df["Station"].nunique()
    report["unique station spellings (before -> after)"] = (
        f"{stations_before} -> {stations_after}"
    )

    # 4. Standardise line names (see clean_line above).
    df["Line"] = df["Line"].map(clean_line)
    lines_after = df["Line"].nunique()
    report["unique line values (before -> after)"] = (
        f"{lines_before} -> {lines_after}"
    )
    report["rows with line unknown after cleaning"] = int(df["Line"].isna().sum())

    # 5. Validate: these must all hold before the file is used for modelling.
    assert (df["Min Delay"] >= 0).all(), "negative Min Delay survived cleaning"
    assert (df["Min Gap"].dropna() >= 0).all(), "negative Min Gap survived"
    assert df["Station"].notna().all(), "missing Station after cleaning"
    assert df["Code"].notna().all(), "missing Code after cleaning"
    assert df["datetime"].notna().all(), "missing datetime after cleaning"
    assert df["datetime"].is_monotonic_increasing, "rows out of date order"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # --- Before / after report -------------------------------------------
    print(f"Input : {input_path} ({n_start:,} rows)")
    print(f"Output: {output_path} ({len(df):,} rows)")
    print()
    for key, value in report.items():
        print(f"  {key}: {value}")
    print()
    print("Delay minutes after cleaning:")
    print(f"  mean {df['Min Delay'].mean():.2f}  median {df['Min Delay'].median():.0f}  "
          f"max {df['Min Delay'].max():.0f}")
    print(f"  rows by line: {df['Line'].value_counts(dropna=False).to_dict()}")
    print()
    print("Note: the remaining station spellings include free-text entries "
          "(e.g. 'SHEPPARD TO EGLINTON') that describe a stretch of track, "
          "not a station. They are kept as-is; map or drop the biggest ones "
          "by hand if they matter for a station-level feature.")


if __name__ == "__main__":
    main()
