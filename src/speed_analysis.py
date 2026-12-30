
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_speed_estimates.csv"

SUMMARY_CSV = PROCESSED_DIR / "speed_analysis_summary.csv"
TRACK_CSV = PROCESSED_DIR / "track_speed_summary.csv"

DISTRIBUTION_PLOT = PROCESSED_DIR / "speed_distribution.png"
TIME_PLOT = PROCESSED_DIR / "speed_over_time.png"
CARRIAGEWAY_PLOT = PROCESSED_DIR / "carriageway_comparison.png"

SPEED_COLUMN = "longitudinal_estimated_speed_kmh"


def load_data():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "track_id",
        "carriageway",
        "timestamp_seconds",
        SPEED_COLUMN
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df = df.dropna(subset=[SPEED_COLUMN]).copy()

    df = df[
        (df[SPEED_COLUMN] >= 0) &
        (df[SPEED_COLUMN] <= 180)
    ]

    return df


def generate_overall_summary(df):

    summary = pd.DataFrame([{
        "total_speed_observations": len(df),
        "unique_vehicle_tracks": df["track_id"].nunique(),
        "average_speed_kmh": df[SPEED_COLUMN].mean(),
        "median_speed_kmh": df[SPEED_COLUMN].median(),
        "minimum_speed_kmh": df[SPEED_COLUMN].min(),
        "maximum_speed_kmh": df[SPEED_COLUMN].max(),
        "speed_std_deviation": df[SPEED_COLUMN].std()
    }])

    summary.to_csv(SUMMARY_CSV, index=False)

    print("\nOVERALL SPEED SUMMARY")
    print(summary.to_string(index=False))


def generate_track_summary(df):

    track_summary = (
        df.groupby(["track_id", "carriageway"])
        .agg(
            observations=(SPEED_COLUMN, "count"),
            average_speed_kmh=(SPEED_COLUMN, "mean"),
            median_speed_kmh=(SPEED_COLUMN, "median"),
            maximum_speed_kmh=(SPEED_COLUMN, "max"),
            minimum_speed_kmh=(SPEED_COLUMN, "min"),
            speed_std_deviation=(SPEED_COLUMN, "std")
        )
        .reset_index()
    )

    track_summary.to_csv(TRACK_CSV, index=False)

    print("\nTRACK SUMMARY")
    print(track_summary.head(10).to_string(index=False))


def plot_speed_distribution(df):

    plt.figure(figsize=(10, 6))

    plt.hist(
        df[SPEED_COLUMN],
        bins=15,
        edgecolor="black"
    )

    plt.title("Vehicle Speed Distribution")
    plt.xlabel("Estimated Speed (km/h)")
    plt.ylabel("Number of Observations")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(DISTRIBUTION_PLOT, dpi=300)
    plt.close()


def plot_speed_over_time(df):

    plt.figure(figsize=(12, 6))

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("timestamp_seconds")

        plt.plot(
            group["timestamp_seconds"],
            group[SPEED_COLUMN],
            linewidth=1,
            alpha=0.7,
            label=f"Track {track_id}"
        )

    plt.title("Vehicle Speed Over Time")
    plt.xlabel("Video Time (seconds)")
    plt.ylabel("Estimated Speed (km/h)")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(TIME_PLOT, dpi=300)
    plt.close()


def plot_carriageway_comparison(df):

    carriageway_order = ["LEFT", "RIGHT"]

    available = [
        side for side in carriageway_order
        if side in df["carriageway"].astype(str).str.upper().unique()
    ]

    grouped_data = []

    for side in available:

        values = df.loc[
            df["carriageway"].astype(str).str.upper() == side,
            SPEED_COLUMN
        ].dropna()

        grouped_data.append(values)

    plt.figure(figsize=(8, 6))

    plt.boxplot(
        grouped_data,
        tick_labels=available
    )

    plt.title("Vehicle Speed Comparison by Carriageway")
    plt.xlabel("Carriageway")
    plt.ylabel("Estimated Speed (km/h)")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(CARRIAGEWAY_PLOT, dpi=300)
    plt.close()


def main():

    print("\nVEHICLE SPEED ANALYSIS")
    print("=" * 50)

    df = load_data()

    print(f"Valid speed observations: {len(df)}")
    print(f"Unique vehicle tracks: {df['track_id'].nunique()}")

    generate_overall_summary(df)

    generate_track_summary(df)

    plot_speed_distribution(df)

    plot_speed_over_time(df)

    plot_carriageway_comparison(df)

    print("\nGenerated files:")

    print(SUMMARY_CSV)
    print(TRACK_CSV)
    print(DISTRIBUTION_PLOT)
    print(TIME_PLOT)
    print(CARRIAGEWAY_PLOT)

    print("\nSpeed analysis completed successfully.")


if __name__ == "__main__":
    main()
