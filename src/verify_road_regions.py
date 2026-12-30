
import sys
import json
import cv2
import numpy as np
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config.settings import CALIBRATION_DIR

image_path = CALIBRATION_DIR / "IMG_1500_calibration.jpg"
json_path = CALIBRATION_DIR / "road_regions.json"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

with open(json_path, "r") as file:
    data = json.load(file)

overlay = image.copy()

for side, color in [
    ("left", (0, 255, 0)),
    ("right", (255, 150, 0))
]:
    points = np.array(data[side], dtype=np.int32)

    cv2.fillPoly(overlay, [points], color)
    cv2.polylines(
        overlay,
        [points],
        True,
        (255, 255, 255),
        5
    )

    for index, point in enumerate(points):
        cv2.circle(
            overlay,
            tuple(point),
            12,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            overlay,
            str(index + 1),
            tuple(point + [15, -15]),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3
        )

result = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)

display_width = 1280
scale = display_width / result.shape[1]

result = cv2.resize(
    result,
    None,
    fx=scale,
    fy=scale
)

output_path = CALIBRATION_DIR / "verified_road_regions.jpg"

cv2.imwrite(str(output_path), result)

cv2.imshow("Verified Road Regions", result)

print("Left region: Green")
print("Right region: Orange")
print(f"Saved visualization: {output_path}")

cv2.waitKey(0)
cv2.destroyAllWindows()
