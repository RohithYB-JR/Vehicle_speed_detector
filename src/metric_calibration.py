# FILE: src/metric_calibration.py

import json
from pathlib import Path

import cv2
import numpy as np

from config import settings

CAL_DIR = settings.CALIBRATION_DIR

ROAD_FILE = CAL_DIR / "road_regions.json"

# Provisional Indian highway assumption:
# 3 lanes x 3.5 metres per lane.
LANE_WIDTH_M = 3.5
LANES = 3
CARRIAGEWAY_WIDTH_M = LANE_WIDTH_M * LANES

OUTPUTS = {
    "LEFT": CAL_DIR / "metric_calibration_left.json",
    "RIGHT": CAL_DIR / "metric_calibration_right.json",
}


def main():
    with open(ROAD_FILE, encoding="utf-8") as f:
        regions = json.load(f)

    print("\nMETRIC ROAD CALIBRATION")
    print("=" * 45)
    print(f"Assumed lane width: {LANE_WIDTH_M:.2f} m")
    print(f"Number of lanes: {LANES}")
    print(f"Assumed carriageway width: {CARRIAGEWAY_WIDTH_M:.2f} m")
    print()
    print("You must identify a known longitudinal distance.")
    print("Example: a confirmed road-marking dash and gap sequence.")
    print("Do not guess this distance.")

    try:
        length = float(input("\nKnown longitudinal reference length (metres): "))
    except ValueError:
        raise ValueError("Enter a valid numeric distance.")

    if not np.isfinite(length) or length <= 0:
        raise ValueError("Reference length must be positive.")

    reference_description = input(
        "Describe the reference (e.g. verified marking sequence): "
    ).strip()

    if not reference_description:
        raise ValueError("A reference description is required.")

    for side in ("LEFT", "RIGHT"):
        source = np.asarray(regions[side.lower()], dtype=np.float32)

        if source.shape != (4, 2):
            raise ValueError(f"{side}: expected four road corner points.")

        # Source order:
        # top-left, top-right, bottom-right, bottom-left
        destination = np.asarray([
            [0.0, 0.0],
            [CARRIAGEWAY_WIDTH_M, 0.0],
            [CARRIAGEWAY_WIDTH_M, length],
            [0.0, length],
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(source, destination)

        if not np.isfinite(matrix).all():
            raise ValueError(f"{side}: invalid transformation matrix.")

        data = {
            "side": side,
            "image_width": regions["image_width"],
            "image_height": regions["image_height"],
            "source_points": source.tolist(),
            "destination_points_meters": destination.tolist(),
            "homography_image_to_meters": matrix.tolist(),
            "coordinate_unit": "meters",
            "assumed_lane_width_meters": LANE_WIDTH_M,
            "lanes_per_carriageway": LANES,
            "carriageway_width_meters": CARRIAGEWAY_WIDTH_M,
            "longitudinal_reference_length_meters": length,
            "longitudinal_reference_description": reference_description,
            "calibration_status": "ASSUMED_REFERENCE",
            "calibration_confidence": "UNVERIFIED"
        }

        with open(OUTPUTS[side], "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

        print(f"\n{side} calibration saved:")
        print(OUTPUTS[side])

    print("\nCalibration files generated.")
    print("Status: ASSUMED_REFERENCE / UNVERIFIED")
    print("Validate the dimensions before claiming accurate real-world speeds.")


if __name__ == "__main__":
    main()