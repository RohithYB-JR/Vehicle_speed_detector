
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

SPEED_FILE = DATA_DIR / "continuous_speed_final.csv"
DETECTION_FILE = DATA_DIR / "tracking_detections_final.csv"
LIFECYCLE_FILE = DATA_DIR / "track_lifecycle_final.csv"
VIOLATION_FILE = DATA_DIR / "violation_events_final.csv"


def heading(text):
    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def load_csv(path):
    if not path.exists():
        print(f"MISSING FILE: {path.name}")
        return None

    try:
        df = pd.read_csv(path)
        print(f"{path.name}: {len(df)} rows, {len(df.columns)} columns")
        return df
    except pd.errors.EmptyDataError:
        print(f"{path.name}: empty file (no columns)")
        return pd.DataFrame()
    except Exception as error:
        print(f"Could not read {path.name}: {error}")
        return None


def find_column(df, candidates):
    lookup = {str(column).lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def main():
    heading("VEHICLE SPEED ESTIMATION - DATA QUALITY CHECK")

    speed = load_csv(SPEED_FILE)
    detections = load_csv(DETECTION_FILE)
    lifecycle = load_csv(LIFECYCLE_FILE)
    violations = load_csv(VIOLATION_FILE)

    if speed is None or speed.empty:
        print("\nNo speed observations available. Cannot continue.")
        return

    heading("1. SPEED DATA STRUCTURE")
    print("Columns:", list(speed.columns))
    print("\nMissing values:")
    print(speed.isna().sum().to_string())

    speed_col = find_column(
    speed,
    ["estimated_speed_kmh", "raw_speed_kmh", "speed_kmh", "speed", "estimated_speed"]
    )
    track_col = find_column(speed, ["track_id", "vehicle_id", "id"])
    time_col = find_column(speed, ["timestamp_seconds", "timestamp", "time"])
    side_col = find_column(speed, ["carriageway", "side"])
    confidence_col = find_column(speed, ["calibration_confidence"])

    if speed_col is None:
        print("\nERROR: Could not identify the speed column.")
        return

    speed[speed_col] = pd.to_numeric(speed[speed_col], errors="coerce")
    valid = speed[speed_col].dropna()

    heading("2. SPEED DISTRIBUTION")
    if valid.empty:
        print("No numeric speed values found.")
    else:
        print(valid.describe(percentiles=[
            0.05, 0.25, 0.50, 0.75, 0.95
        ]).round(2).to_string())

        print("\nBasic range checks:")
        print("Negative speeds:", int((valid < 0).sum()))
        print("Zero speeds:", int((valid == 0).sum()))
        print("Above 120 km/h:", int((valid > 120).sum()))
        print("Above 180 km/h:", int((valid > 180).sum()))

    heading("3. VEHICLE AND TRACK QUALITY")
    if track_col:
        speed[track_col] = pd.to_numeric(
            speed[track_col], errors="coerce"
        )
        print("Vehicles with speed observations:",
              speed[track_col].nunique())

        per_track = speed.groupby(track_col)[speed_col].agg(
            ["count", "mean", "median", "min", "max", "std"]
        )
        print("\nObservations per vehicle:")
        print(per_track["count"].describe().round(2).to_string())

        print("\nVehicles with the highest mean speeds:")
        print(
            per_track.sort_values("mean", ascending=False)
            .head(10).round(2).to_string()
        )

        print("\nVehicles with the lowest mean speeds:")
        print(
            per_track.sort_values("mean", ascending=True)
            .head(10).round(2).to_string()
        )
    else:
        print("Track ID column not found.")

    heading("4. TIME AND CARRIAGEWAY CHECKS")
    if time_col:
        speed[time_col] = pd.to_numeric(
            speed[time_col], errors="coerce"
        )
        print("Missing timestamps:", int(speed[time_col].isna().sum()))
        print("Duplicate timestamps:", int(speed[time_col].duplicated().sum()))
        print("Timestamp range:",
              speed[time_col].min(), "to", speed[time_col].max())

    if side_col:
        print("\nObservations by carriageway:")
        print(speed[side_col].value_counts(dropna=False).to_string())

    if confidence_col:
        print("\nCalibration confidence:")
        print(speed[confidence_col].value_counts(dropna=False).to_string())

    heading("5. OTHER OUTPUT CHECKS")
    if detections is not None and not detections.empty:
        print("Detection columns:", list(detections.columns))
        print("Detection rows:", len(detections))
        if "track_id" in detections.columns:
            print("Detection track IDs:",
                  detections["track_id"].nunique())

    if lifecycle is not None and not lifecycle.empty:
        print("Lifecycle rows:", len(lifecycle))
        print("Lifecycle columns:", list(lifecycle.columns))

    if violations is not None:
        print("Violation event rows:", len(violations))
        if not violations.empty:
            print(violations.head(10).to_string(index=False))

    heading("6. VALIDATION CONCLUSION")
    print("This script checks data consistency, not real-world accuracy.")
    print("Calibration remains UNVERIFIED until physical measurements")
    print("or independent ground-truth speed measurements are available.")
    print("\nData quality check completed.")


if __name__ == "__main__":
    main()
