
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config.settings import (
    LEFT_PIXELS_PER_METER,
    RIGHT_PIXELS_PER_METER,
    CALIBRATION_TYPE,
    CALIBRATION_CONFIDENCE
)

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_coordinates.csv"
OUTPUT_CSV = PROCESSED_DIR / "vehicle_physical_coordinates.csv"


def main():

    print("\nPHYSICAL COORDINATE SCALING")
    print("-" * 45)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "track_id",
        "carriageway",
        "timestamp_seconds",
        "road_x",
        "road_y"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df["pixels_per_meter"] = df["carriageway"].map({
        "LEFT": LEFT_PIXELS_PER_METER,
        "RIGHT": RIGHT_PIXELS_PER_METER
    })

    if df["pixels_per_meter"].isna().any():
        raise ValueError("Unknown carriageway found.")

    # Convert image-space coordinates to approximate metres.
    df["road_x_m"] = (
        df["road_x"] / df["pixels_per_meter"]
    )

    df["road_y_m"] = (
        df["road_y"] / df["pixels_per_meter"]
    )

    df["calibration_type"] = CALIBRATION_TYPE
    df["calibration_confidence"] = CALIBRATION_CONFIDENCE

    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Total records: {len(df)}")
    print(f"Calibration: {CALIBRATION_TYPE}")
    print(f"Confidence: {CALIBRATION_CONFIDENCE}")

    print("\nSample physical coordinates:")

    print(
        df[
            [
                "track_id",
                "carriageway",
                "road_x_m",
                "road_y_m"
            ]
        ].head(10).to_string(index=False)
    )

    print(f"\nOutput saved: {OUTPUT_CSV}")
    print("\nScaling completed.")


if __name__ == "__main__":
    main()
