from pathlib import Path

import pandas as pd

# --- Paths -----------------------------------------------------------------
# __file__ is this script's location; the repo root is the folder it sits in.
# Using paths relative to the script (not hardcoded absolute paths) means
# the script works on any machine, including a fresh clone of your repo.
REPO_ROOT = Path(__file__).resolve().parent
RAW_DIR = REPO_ROOT / "data" / "raw"

FILE_2024 = RAW_DIR / "ttc-subway-delay-data-2024.xlsx"
FILE_2025 = RAW_DIR / "TTC_Subway_Delay_Data_since_2025.csv"
OUT_FILE = RAW_DIR / "ttc_delays_combined.csv"

# The 10 columns both files share. The CSV has one extra column, `_id`,
# which is just a row number from the open-data portal -- we drop it so
# the two files line up exactly before stacking them.
COLUMNS = [
    "Date",
    "Time",
    "Day",
    "Station",
    "Code",
    "Min Delay",
    "Min Gap",
    "Bound",
    "Line",
    "Vehicle",
]


def load_2024() -> pd.DataFrame:
    """Load the 2024 spreadsheet.

    The workbook has a single sheet named "Subway" and the first row is
    the header. openpyxl (via pandas) reads the Date column as real
    datetimes already; we convert it to plain dates for consistency
    with the CSV file.
    """
    df = pd.read_excel(FILE_2024, sheet_name="Subway")
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df[COLUMNS]


def load_2025() -> pd.DataFrame:
    """Load the 2025+ CSV.

    The CSV's extra `_id` column is dropped here (see COLUMNS above).
    Its Date column is text like "2025-01-01", so we parse it into
    dates the same way as the 2024 file.
    """
    df = pd.read_csv(FILE_2025)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df[COLUMNS]


def main() -> None:
    # --- Load both years ---------------------------------------------------
    df_2024 = load_2024()
    df_2025 = load_2025()
    print(f"2024 file: {len(df_2024):,} rows")
    print(f"2025+ file: {len(df_2025):,} rows")

    # --- Combine ------------------------------------------------------------
    # pd.concat stacks the two frames on top of each other. ignore_index=True
    # renumbers the rows 0..N so the old row numbers from each file do not
    # collide. sort_values puts everything in chronological order.
    df = pd.concat([df_2024, df_2025], ignore_index=True)

    # Build one proper timestamp from the separate Date and Time columns.
    # Time is text like "02:10"; combining it with Date gives e.g.
    # 2025-01-01 02:10:00, which is what you need for time-based splits
    # and for joining hourly weather later.
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str)
    )
    df = df.sort_values("datetime").reset_index(drop=True)

    # --- Save the combined raw file -----------------------------------------
    # This is still "raw" data -- we have only stacked and sorted it, not
    # cleaned it. Cleaning (dropping bad rows, standardising station and
    # line names) is a separate, later step, and keeping raw separate from
    # cleaned means you can always re-do cleaning from this file.
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"\nSaved combined file: {OUT_FILE} ({len(df):,} rows)")

    # --- Sanity checks -------------------------------------------------------
    # These are quick assertions, not the full analysis. They catch the
    # common failure modes: a truncated download, a changed file format,
    # or a date column that did not parse.
    print("\n--- Sanity checks ---")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"Rows per year:\n{df['datetime'].dt.year.value_counts().sort_index()}")
    print(f"\nMissing values per column:\n{df.isna().sum()}")
    print(f"\nRows per Line (top 10):\n{df['Line'].value_counts().head(10)}")

    # The delay column should be numeric and never negative. If this
    # assert fails, the file format changed and the numbers need a look.
    assert pd.api.types.is_numeric_dtype(df["Min Delay"]), "Min Delay is not numeric"
    assert (df["Min Delay"] >= 0).all(), "Min Delay has negative values"
    print("\nAll sanity checks passed.")


if __name__ == "__main__":
    main()
