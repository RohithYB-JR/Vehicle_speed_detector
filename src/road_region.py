
import sys
import json
import cv2
import numpy as np
from pathlib import Path

# Add project root to Python path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config.settings import CALIBRATION_DIR

# Input files
image_path = CALIBRATION_DIR / "IMG_1500_calibration.jpg"
points_path = CALIBRATION_DIR / "road_points.json"

# Load image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Load selected points
with open(points_path, "r") as file:
    data = json.load(file)

# Display image at a manageable size
display_width = 1280
scale = display_width / image.shape[1]

display_image = cv2.resize(
    image,
    None,
    fx=scale,
    fy=scale
)

# Collect polygon points interactively
polygons = {
    "left": [],
    "right": []
}

current_side = "left"

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        original_x = int(x / scale)
        original_y = int(y / scale)

        polygons[current_side].append([original_x, original_y])

        print(
            f"{current_side.upper()} polygon point: "
            f"({original_x}, {original_y})"
        )

cv2.namedWindow("Road Region Selection", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Road Region Selection", mouse_callback)

print("\nROAD REGION SELECTION")
print("Click points around the LEFT road boundary in order.")
print("Press R to switch to RIGHT carriageway.")
print("Click points around the RIGHT road boundary in order.")
print("Press S to save polygons.")
print("Press Q to quit without saving.")

while True:
    frame = display_image.copy()

    for side, side_points in polygons.items():
        if side_points:
            scaled_points = np.array(
                [[int(x * scale), int(y * scale)] for x, y in side_points],
                dtype=np.int32
            )

            for point in scaled_points:
                cv2.circle(frame, tuple(point), 5, (0, 255, 0), -1)

            if len(scaled_points) >= 2:
                cv2.polylines(
                    frame,
                    [scaled_points],
                    isClosed=False,
                    color=(0, 255, 255),
                    thickness=2
                )

            if len(scaled_points) >= 3:
                cv2.polylines(
                    frame,
                    [scaled_points],
                    isClosed=True,
                    color=(0, 255, 0),
                    thickness=2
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

    cv2.imshow("Road Region Selection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):
        current_side = "right"
        print("\nNow selecting RIGHT carriageway.")

    elif key == ord("s"):
        if len(polygons["left"]) < 3 or len(polygons["right"]) < 3:
            print("Please select at least 3 points for each road.")
            continue

        output_path = CALIBRATION_DIR / "road_regions.json"

        region_data = {
            "image_width": image.shape[1],
            "image_height": image.shape[0],
            "left": polygons["left"],
            "right": polygons["right"]
        }

        with open(output_path, "w") as file:
            json.dump(region_data, file, indent=4)

        print(f"\nRoad regions saved: {output_path}")
        break

    elif key == ord("q"):
        print("\nSelection cancelled.")
        break

cv2.destroyAllWindows()