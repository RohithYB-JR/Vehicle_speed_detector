
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_physical_coordinates.csv"
OUTPUT_CSV = PROCESSED_DIR / "vehicle_speed_estimates.csv"

SMOOTHING_WINDOW = 5
MIN_TIME_INTERVAL = 0.08
MAX_SPEED_KMH = 180


def calculate_vehicle_speed(group):

    group = group.sort_values("timestamp_seconds").copy()

    # Calculate movement between consecutive observations.
    dx = group["road_x_m"].diff()
    dy = group["road_y_m"].diff()

    time_difference = group["timestamp_seconds"].diff()

    # Euclidean distance: considers movement on both axes.
    euclidean_distance = np.sqrt(dx ** 2 + dy ** 2)

    # Longitudinal distance: considers movement along road_y.
    longitudinal_distance = dy.abs()

    # Validate time intervals, allowing for floating-point precision.
    valid_time = (
        time_difference >= MIN_TIME_INTERVAL - 1e-9
    ) & (time_difference > 0)

    # Calculate Euclidean speed.
    euclidean_speed = (
        euclidean_distance / time_difference
    ) * 3.6

    euclidean_speed = euclidean_speed.where(valid_time)

    # Calculate longitudinal speed.
    longitudinal_speed = (
        longitudinal_distance / time_difference
    ) * 3.6

    longitudinal_speed = longitudinal_speed.where(valid_time)

    # Remove physically implausible estimates.
    euclidean_speed = euclidean_speed.where(
        euclidean_speed <= MAX_SPEED_KMH
    )

    longitudinal_speed = longitudinal_speed.where(
        longitudinal_speed <= MAX_SPEED_KMH
    )

    # Store Euclidean measurements.
    group["distance_m"] = euclidean_distance
    group["raw_speed_kmh"] = euclidean_speed

    # Store longitudinal measurements.
    group["longitudinal_distance_m"] = longitudinal_distance
    group["longitudinal_raw_speed_kmh"] = longitudinal_speed

    group["time_difference_seconds"] = time_difference

    # Smooth Euclidean speed using rolling median.
    group["estimated_speed_kmh"] = (
        group["raw_speed_kmh"]
        .rolling(
            window=SMOOTHING_WINDOW,
            min_periods=1
        )
        .median()
    )

    # Smooth longitudinal speed using rolling median.
    group["longitudinal_estimated_speed_kmh"] = (
        group["longitudinal_raw_speed_kmh"]
        .rolling(
            window=SMOOTHING_WINDOW,
            min_periods=1
        )
        .median()
    )

    return group


def main():

    print("\nVEHICLE SPEED ESTIMATION")
    print("-" * 50)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "track_id",
        "carriageway",
        "timestamp_seconds",
        "road_x_m",
        "road_y_m"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    results = []

    # Calculate speed independently for each vehicle track.
    for track_id, group in df.groupby("track_id"):

        group = calculate_vehicle_speed(group)
        results.append(group)

    output = pd.concat(results, ignore_index=True)

    output = output.sort_values(
        ["track_id", "timestamp_seconds"]
    )

    output.to_csv(OUTPUT_CSV, index=False)

    # Collect valid estimates.
    euclidean_speeds = output[
        "estimated_speed_kmh"
    ].dropna()

    longitudinal_speeds = output[
        "longitudinal_estimated_speed_kmh"
    ].dropna()

    print(f"Total observations: {len(output)}")

    print(
        f"Valid Euclidean estimates: "
        f"{len(euclidean_speeds)}"
    )

    print(
        f"Valid longitudinal estimates: "
        f"{len(longitudinal_speeds)}"
    )

    if not euclidean_speeds.empty:

        print(
            f"\nAverage Euclidean speed: "
            f"{euclidean_speeds.mean():.2f} km/h"
        )

        print(
            f"Maximum Euclidean speed: "
            f"{euclidean_speeds.max():.2f} km/h"
        )

    if not longitudinal_speeds.empty:

        print(
            f"\nAverage longitudinal speed: "
            f"{longitudinal_speeds.mean():.2f} km/h"
        )

        print(
            f"Maximum longitudinal speed: "
            f"{longitudinal_speeds.max():.2f} km/h"
        )

    print("\nSample results:")

    sample_columns = [
        "track_id",
        "timestamp_seconds",
        "distance_m",
        "longitudinal_distance_m",
        "time_difference_seconds",
        "estimated_speed_kmh",
        "longitudinal_estimated_speed_kmh"
    ]

    print(
        output[sample_columns]
        .head(15)
        .to_string(index=False)
    )

    print(f"\nOutput saved: {OUTPUT_CSV}")
    print("\nSpeed estimation completed.")


if __name__ == "__main__":
    main()
