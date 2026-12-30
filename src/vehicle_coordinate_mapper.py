
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
CALIBRATION_DIR = PROJECT_DIR / "data" / "calibration"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_CSV = PROCESSED_DIR / "vehicle_positions.csv"
OUTPUT_CSV = PROCESSED_DIR / "vehicle_coordinates.csv"

LEFT_CALIBRATION = CALIBRATION_DIR / "perspective_calibration.json"
RIGHT_CALIBRATION = CALIBRATION_DIR / "perspective_calibration_right.json"

# Resolution used by vehicle_position_history.py
POSITION_IMAGE_WIDTH = 1280
POSITION_IMAGE_HEIGHT = 720

def load_calibration(path):
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    with open(path, "r") as file:
        data = json.load(file)

    matrix = np.array(data["homography_matrix"], dtype=np.float64)

    if matrix.shape != (3, 3):
        raise ValueError(f"Invalid homography matrix in {path.name}")

    calibration_width = data["image_width"]
    calibration_height = data["image_height"]

    scale_x = calibration_width / POSITION_IMAGE_WIDTH
    scale_y = calibration_height / POSITION_IMAGE_HEIGHT

    return matrix, scale_x, scale_y

def transform_point(x, y, matrix, scale_x, scale_y):
    # Convert 1280x720 coordinates to calibration resolution.
    original_x = float(x) * scale_x
    original_y = float(y) * scale_y

    point = np.array(
        [[[original_x, original_y]]],
        dtype=np.float32
    )

    transformed = cv2.perspectiveTransform(point, matrix)

    road_x = float(transformed[0, 0, 0])
    road_y = float(transformed[0, 0, 1])

    return road_x, road_y

def main():
    print("\nVEHICLE COORDINATE MAPPING")
    print("-" * 40)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Position history CSV not found: {INPUT_CSV}")

    left_cal = load_calibration(LEFT_CALIBRATION)
    right_cal = load_calibration(RIGHT_CALIBRATION)

    print("LEFT calibration loaded.")
    print("RIGHT calibration loaded.")
    print("Coordinate resolution scaling enabled.")

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "frame", "timestamp_seconds", "track_id",
        "class_id", "carriageway", "center_x", "bottom_y"
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    road_x_values = []
    road_y_values = []

    for _, row in df.iterrows():
        carriageway = str(row["carriageway"]).upper()

        if carriageway == "LEFT":
            matrix, scale_x, scale_y = left_cal
        elif carriageway == "RIGHT":
            matrix, scale_x, scale_y = right_cal
        else:
            raise ValueError(f"Unknown carriageway: {carriageway}")

        road_x, road_y = transform_point(
            row["center_x"],
            row["bottom_y"],
            matrix,
            scale_x,
            scale_y
        )

        road_x_values.append(road_x)
        road_y_values.append(road_y)

    df["road_x"] = road_x_values
    df["road_y"] = road_y_values

    df.to_csv(OUTPUT_CSV, index=False)

    print("\nCoordinate mapping completed.")
    print(f"Total records: {len(df)}")
    print(f"Output saved: {OUTPUT_CSV}")

    print("\nSample transformed positions:")
    print(
        df[
            ["track_id", "carriageway", "center_x", "bottom_y",
             "road_x", "road_y"]
        ].head(10).to_string(index=False)
    )

    print(
        "\nNOTE: These are bird's-eye image coordinates, "
        "not real-world metres."
    )

if __name__ == "__main__":
    main()