import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files; no display window needed
import matplotlib.pyplot as plt
import pandas as pd

INPUT_DEFAULT = Path("data/processed/ttc_delays_clean.csv")
FIGURES_DIR = Path("reports/figures")
SUMMARY_PATH = Path("reports/eda_summary.md")


def profile_target(df: pd.DataFrame) -> list[str]:
    """Step 1: describe the thing you will later try to predict."""
    delay = df["Min Delay"]
    lines = [
        f"Rows: {len(df):,} incidents, "
        f"{df['datetime'].min():%Y-%m-%d} to {df['datetime'].max():%Y-%m-%d}",
        f"Min Delay: mean {delay.mean():.2f} min, median {delay.median():.0f} min, "
        f"max {delay.max():.0f} min",
        f"Zero-delay incidents: {(delay == 0).mean():.1%} of rows",
        f"Delays over 5 minutes: {(delay > 5).mean():.1%} of rows "
        f"({(delay > 5).sum():,} incidents) - this is Task B's target",
    ]
    return lines


def chart_distribution(df: pd.DataFrame) -> Path:
    """Step 2: histogram of non-zero delays, log y-axis."""
    nonzero = df.loc[df["Min Delay"] > 0, "Min Delay"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(nonzero, bins=range(0, 65, 2), color="#c8102e", edgecolor="white")
    ax.set_yscale("log")
    ax.set_xlabel("Delay minutes (incidents over 60 min grouped in the last bin)")
    ax.set_ylabel("Incidents (log scale)")
    ax.set_title("TTC subway delay distribution, delays of 1+ minutes")
    fig.tight_layout()
    path = FIGURES_DIR / "01_delay_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_by_hour(df: pd.DataFrame) -> Path:
    """Step 3: mean delay by hour of day, weekday vs weekend."""
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["is_weekend"] = df["datetime"].dt.dayofweek >= 5
    by_hour = df.groupby(["is_weekend", "hour"])["Min Delay"].mean().unstack(0)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(by_hour.index, by_hour[False], marker="o", label="Weekday")
    ax.plot(by_hour.index, by_hour[True], marker="s", label="Weekend")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (incident logged)")
    ax.set_ylabel("Mean delay (minutes)")
    ax.set_title("Mean TTC delay by hour: weekday vs weekend")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FIGURES_DIR / "02_delay_by_hour.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    worst = by_hour[False].idxmax()
    return path, worst, by_hour.loc[worst, False]


def chart_by_line(df: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    """Step 4: incident count and mean delay per line."""
    by_line = (
        df.dropna(subset=["Line"])
        .groupby("Line")["Min Delay"]
        .agg(incidents="count", mean_delay="mean", total_delay="sum")
        .sort_values("incidents", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(by_line.index, by_line["incidents"], color="#003da5", alpha=0.85)
    ax.set_ylabel("Incidents logged")
    ax2 = ax.twinx()
    ax2.plot(by_line.index, by_line["mean_delay"], color="#c8102e",
             marker="o", linewidth=2)
    ax2.set_ylabel("Mean delay (minutes)")
    ax.set_title("TTC incidents (bars) and mean delay (red dots) by line")
    fig.tight_layout()
    path = FIGURES_DIR / "03_delay_by_line.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, by_line


def top_stations(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Step 5: stations where total lost minutes pile up."""
    return (
        df.groupby("Station")["Min Delay"]
        .agg(incidents="count", mean_delay="mean", total_delay="sum")
        .sort_values("total_delay", ascending=False)
        .head(n)
        .round(2)
    )


def main() -> None:
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_DEFAULT
    df = pd.read_csv(input_path, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    # Sanity checks: fail loudly if this is not the cleaned file.
    assert (df["Min Delay"] >= 0).all(), "negative Min Delay - run clean_ttc_data.py first"
    assert df["datetime"].notna().all(), "missing datetime values"

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    profile = profile_target(df)
    fig1 = chart_distribution(df)
    fig2, worst_hour, worst_mean = chart_by_hour(df)
    fig3, by_line = chart_by_line(df)
    stations = top_stations(df)

    summary = [
        "# TTC delay EDA summary",
        "",
        *[f"- {line}" for line in profile],
        f"- Worst weekday hour by mean delay: {worst_hour:02d}:00 "
        f"({worst_mean:.2f} min mean)",
        "",
        "## By line",
        "",
        "```",
        by_line.round(2).to_string(),
        "```",
        "",
        "## Top 10 stations by total delay minutes",
        "",
        "```",
        stations.to_string(),
        "```",
        "",
        "Note: some Station values are free-text track descriptions kept "
        "from cleaning - check names before quoting them.",
    ]
    SUMMARY_PATH.write_text("\n".join(summary) + "\n")

    print("\n".join(profile))
    print(f"Worst weekday hour: {worst_hour:02d}:00 ({worst_mean:.2f} min mean delay)")
    print("\nBy line:")
    print(by_line.round(2).to_string())
    print("\nTop 10 stations by total delay minutes:")
    print(stations.to_string())
    print(f"\nCharts written to {FIGURES_DIR}/ : {fig1.name}, {fig2.name}, {fig3.name}")
    print(f"Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
