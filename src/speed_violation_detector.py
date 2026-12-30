
import sys
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config.settings import SPEED_LIMIT_KMH

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_speed_estimates.csv"

VIOLATION_CSV = PROCESSED_DIR / "speed_violations.csv"
SUMMARY_CSV = PROCESSED_DIR / "violation_summary.csv"

SPEED_COLUMN = "longitudinal_estimated_speed_kmh"

# Require at least two consecutive observations above the limit.
MIN_CONSECUTIVE_OBSERVATIONS = 2


def detect_violations(df):

    results = []

    for track_id, group in df.groupby("track_id"):

        group = group.sort_values("timestamp_seconds").copy()

        group["above_speed_limit"] = (
            group[SPEED_COLUMN] > SPEED_LIMIT_KMH
        )

        # Start a new group whenever the above-limit status changes.
        group["status_group"] = (
            group["above_speed_limit"]
            .ne(group["above_speed_limit"].shift())
            .cumsum()
        )

        # Count consecutive above-limit observations.
        group["consecutive_count"] = (
            group.groupby("status_group")["above_speed_limit"]
            .transform("size")
        )

        group["violation"] = (
            group["above_speed_limit"] &
            (
                group["consecutive_count"]
                >= MIN_CONSECUTIVE_OBSERVATIONS
            )
        )

        results.append(group)

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


def generate_violation_report(df):

    violations = df[df["violation"]].copy()

    if violations.empty:

        print("\nNo potential speed-limit violations detected.")

        violations.to_csv(VIOLATION_CSV, index=False)

        return violations

    violations["speed_excess_kmh"] = (
        violations[SPEED_COLUMN] - SPEED_LIMIT_KMH
    )

    violations = violations[
        [
            "track_id",
            "carriageway",
            "timestamp_seconds",
            SPEED_COLUMN,
            "speed_excess_kmh",
            "consecutive_count"
        ]
    ]

    violations.to_csv(VIOLATION_CSV, index=False)

    print("\nPOTENTIAL SPEED VIOLATIONS")
    print(violations.head(20).to_string(index=False))

    return violations


def generate_summary(df, violations):

    total_tracks = df["track_id"].nunique()

    violating_tracks = (
        violations["track_id"].nunique()
        if not violations.empty else 0
    )

    total_violation_observations = len(violations)

    summary = pd.DataFrame([{
        "configured_speed_limit_kmh": SPEED_LIMIT_KMH,
        "total_vehicle_tracks": total_tracks,
        "tracks_with_potential_violations": violating_tracks,
        "violation_observations": total_violation_observations
    }])

    summary.to_csv(SUMMARY_CSV, index=False)

    print("\nVIOLATION SUMMARY")
    print(summary.to_string(index=False))


def main():

    print("\nSPEED-LIMIT VIOLATION DETECTION")
    print("=" * 50)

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

    # Ignore observations without a valid estimated speed.
    df = df.dropna(subset=[SPEED_COLUMN]).copy()

    print(f"Configured speed limit: {SPEED_LIMIT_KMH} km/h")
    print(f"Vehicle tracks analysed: {df['track_id'].nunique()}")
    print(f"Valid observations: {len(df)}")

    detected = detect_violations(df)

    violations = generate_violation_report(detected)

    generate_summary(detected, violations)

    print("\nGenerated files:")
    print(VIOLATION_CSV)
    print(SUMMARY_CSV)

    print("\nViolation detection completed.")


if __name__ == "__main__":
    main()
