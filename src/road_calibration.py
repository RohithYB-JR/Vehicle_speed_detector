import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import cv2
import json

from config.settings import (
    CALIBRATION_DIR,
    PRIMARY_VIDEO,
    LANE_WIDTH_METERS,
)

# Calibration image
image_path = CALIBRATION_DIR / f"{Path(PRIMARY_VIDEO).stem}_calibration.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(
        f"Calibration image not found: {image_path}"
    )

# Resize only for display; preserve original coordinates
display_width = 1280
scale = display_width / image.shape[1]

display_image = cv2.resize(
    image,
    None,
    fx=scale,
    fy=scale
)

points = {
    "left": [],
    "right": []
}

current_side = "left"


def mouse_callback(event, x, y, flags, param):
    global current_side

    if event == cv2.EVENT_LBUTTONDOWN:
        # Convert displayed coordinates to original image coordinates
        original_x = int(x / scale)
        original_y = int(y / scale)

        points[current_side].append([original_x, original_y])

        print(
            f"{current_side.upper()} point "
            f"{len(points[current_side])}: "
            f"({original_x}, {original_y})"
        )


cv2.namedWindow("Road Calibration", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Road Calibration", mouse_callback)

print("\nROAD CALIBRATION")
print("1. Click points on the LEFT carriageway.")
print("2. Press R to switch to RIGHT carriageway.")
print("3. Click points on the RIGHT carriageway.")
print("4. Press S to save.")
print("5. Press Q to quit without saving.")

while True:
    frame = display_image.copy()

    for side, side_points in points.items():
        for i, point in enumerate(side_points):
            x = int(point[0] * scale)
            y = int(point[1] * scale)

            cv2.circle(frame, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                frame,
                f"{side[0].upper()}{i + 1}",
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.putText(
        frame,
        f"Selecting: {current_side.upper()}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("Road Calibration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        current_side = "right"
        print("\nNow selecting RIGHT carriageway.")

    elif key == ord("s"):
        output_path = CALIBRATION_DIR / "road_points.json"

        calibration_data = {
            "lane_width_meters": LANE_WIDTH_METERS,
            "image_width": image.shape[1],
            "image_height": image.shape[0],
            "left": points["left"],
            "right": points["right"]
        }

        with open(output_path, "w") as file:
            json.dump(calibration_data, file, indent=4)

        print(f"\nCalibration points saved to: {output_path}")
        break

    elif key == ord("q"):
        print("\nCalibration cancelled.")
        break

cv2.destroyAllWindows()
