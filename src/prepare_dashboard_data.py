
from pathlib import Path
import json
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

SPEED_FILE = DATA_DIR / "continuous_speed_final.csv"
LIFECYCLE_FILE = DATA_DIR / "track_lifecycle_final.csv"

ALL_OUTPUT = DATA_DIR / "vehicle_summary_all.csv"
REPEATED_OUTPUT = DATA_DIR / "vehicle_summary_repeated.csv"
JSON_OUTPUT = DATA_DIR / "dashboard_summary.json"


def main():
    print("\nPREPARING DASHBOARD DATA")
    print("=" * 55)

    if not SPEED_FILE.exists():
        raise FileNotFoundError(SPEED_FILE)

    speed = pd.read_csv(SPEED_FILE)

    required = [
        "track_id", "timestamp_seconds", "estimated_speed_kmh",
        "raw_speed_kmh", "class_id", "carriageway",
        "calibration_confidence"
    ]

    missing = [column for column in required if column not in speed.columns]
    if missing:
        raise ValueError(f"Missing columns in speed CSV: {missing}")

    speed["track_id"] = pd.to_numeric(speed["track_id"], errors="coerce")
    speed["timestamp_seconds"] = pd.to_numeric(
        speed["timestamp_seconds"], errors="coerce"
    )
    speed["estimated_speed_kmh"] = pd.to_numeric(
        speed["estimated_speed_kmh"], errors="coerce"
    )

    speed = speed.dropna(
        subset=["track_id", "timestamp_seconds", "estimated_speed_kmh"]
    )

    original_rows = len(speed)

    # Remove repeated records for the same vehicle at the same timestamp.
    speed = speed.sort_values("timestamp_seconds")
    speed = speed.drop_duplicates(
        subset=["track_id", "timestamp_seconds"],
        keep="last"
    )

    removed_duplicates = original_rows - len(speed)

    # Aggregate speed observations into one row per vehicle.
    summary = speed.groupby("track_id").agg(
        observation_count=("estimated_speed_kmh", "count"),
        average_speed_kmh=("estimated_speed_kmh", "mean"),
        median_speed_kmh=("estimated_speed_kmh", "median"),
        minimum_speed_kmh=("estimated_speed_kmh", "min"),
        maximum_speed_kmh=("estimated_speed_kmh", "max"),
        first_observation_seconds=("timestamp_seconds", "min"),
        last_observation_seconds=("timestamp_seconds", "max"),
        class_id=("class_id", "first"),
        carriageway=("carriageway", "first"),
        calibration_confidence=("calibration_confidence", "first")
    ).reset_index()

    summary["observation_span_seconds"] = (
        summary["last_observation_seconds"]
        - summary["first_observation_seconds"]
    )

    numeric_columns = [
        "average_speed_kmh",
        "median_speed_kmh",
        "minimum_speed_kmh",
        "maximum_speed_kmh",
        "observation_span_seconds"
    ]

    summary[numeric_columns] = summary[numeric_columns].round(2)

    summary["data_quality"] = summary["observation_count"].apply(
        lambda count: "REPEATED_OBSERVATIONS"
        if count >= 2 else "SINGLE_OBSERVATION"
    )

    # Optional lifecycle information.
    if LIFECYCLE_FILE.exists():
        lifecycle = pd.read_csv(LIFECYCLE_FILE)

        if "track_id" in lifecycle.columns:
            summary = summary.merge(
                lifecycle,
                on="track_id",
                how="left",
                suffixes=("", "_lifecycle")
            )

    repeated = summary[
        summary["observation_count"] >= 2
    ].copy()

    single = summary[
        summary["observation_count"] == 1
    ].copy()

    summary.to_csv(ALL_OUTPUT, index=False)
    repeated.to_csv(REPEATED_OUTPUT, index=False)

    # Dashboard-wide statistics.
    observation_speeds = speed["estimated_speed_kmh"]

    dashboard = {
        "project": "Vehicle Speed Estimation System",
        "calibration_status": "ASSUMED_REFERENCE",
        "calibration_confidence": "UNVERIFIED",
        "speed_unit": "km/h",
        "total_speed_observations": int(len(speed)),
        "unique_vehicles": int(summary["track_id"].nunique()),
        "vehicles_with_repeated_observations": int(len(repeated)),
        "vehicles_with_single_observation": int(len(single)),
        "duplicate_records_removed": int(removed_duplicates),
        "mean_observed_speed_kmh": round(
            float(observation_speeds.mean()), 2
        ),
        "median_observed_speed_kmh": round(
            float(observation_speeds.median()), 2
        ),
        "maximum_observed_speed_kmh": round(
            float(observation_speeds.max()), 2
        ),
        "carriageway_observations": {
            str(key): int(value)
            for key, value in speed["carriageway"].value_counts().items()
        },
        "vehicle_classes": {
            str(key): int(value)
            for key, value in speed["class_id"].value_counts().items()
        },
        "warning": (
            "All physical speed estimates are experimental. "
            "Calibration has not been independently verified."
        )
    }

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(dashboard, file, indent=4)

    print("\nPREPARATION COMPLETE")
    print("=" * 55)
    print("Original valid records:", original_rows)
    print("Duplicate records removed:", removed_duplicates)
    print("Unique vehicles:", len(summary))
    print("Repeated-observation vehicles:", len(repeated))
    print("Single-observation vehicles:", len(single))
    print("\nGenerated files:")
    print(ALL_OUTPUT)
    print(REPEATED_OUTPUT)
    print(JSON_OUTPUT)
    print("\nCalibration confidence: UNVERIFIED")
    print("These are experimental speed estimates.")


if __name__ == "__main__":
    main()
