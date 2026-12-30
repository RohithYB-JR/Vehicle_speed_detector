
import cv2
import json
import math
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CALIBRATION_DIR = PROJECT_DIR / "data" / "calibration"

LANE_WIDTH_METERS = 3.5

IMAGES = {
    "left": CALIBRATION_DIR / "bird_eye_preview.jpg",
    "right": CALIBRATION_DIR / "bird_eye_right.jpg"
}

results = {}


def select_measurement(side, image, position):

    points = []
    display = image.copy()

    window = f"{side.upper()} - {position}"

    def mouse_callback(event, x, y, flags, param):
        nonlocal display

        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

            cv2.circle(display, (x, y), 6, (0, 0, 255), -1)

            if len(points) == 2:
                cv2.line(
                    display,
                    points[0],
                    points[1],
                    (0, 255, 0),
                    2
                )

                distance = math.dist(points[0], points[1])

                cv2.putText(
                    display,
                    f"{distance:.2f} pixels",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(window, display)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse_callback)

    print(f"\n{side.upper()} - {position}")
    print("Select two opposite edges of ONE lane.")
    print("Press R to reset or ESC to cancel.")

    cv2.imshow(window, display)

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            points.clear()
            display = image.copy()
            cv2.imshow(window, display)

        elif key == 27:
            points.clear()
            break

        elif len(points) == 2:
            cv2.waitKey(700)
            break

    cv2.destroyWindow(window)

    if len(points) != 2:
        return None

    pixel_distance = math.dist(points[0], points[1])

    return {
        "point_1": list(points[0]),
        "point_2": list(points[1]),
        "lane_width_meters": LANE_WIDTH_METERS,
        "pixel_distance": pixel_distance,
        "pixels_per_meter": pixel_distance / LANE_WIDTH_METERS
    }


def main():

    for side, image_path in IMAGES.items():

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Image not found: {image_path}")
            continue

        results[side] = {}

        for position in ["top", "middle", "bottom"]:

            measurement = select_measurement(
                side,
                image,
                position
            )

            if measurement is None:
                print("Measurement cancelled.")
                return

            results[side][position] = measurement

    output_path = CALIBRATION_DIR / "lane_width_multiple_measurements.json"

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nMULTIPLE-POINT CALIBRATION RESULTS")
    print("-" * 45)

    for side, measurements in results.items():

        values = [
            item["pixels_per_meter"]
            for item in measurements.values()
        ]

        average = sum(values) / len(values)

        print(f"\n{side.upper()} CARRIAGEWAY")

        for position, item in measurements.items():
            print(
                f"{position.capitalize()}: "
                f"{item['pixels_per_meter']:.2f} px/m"
            )

        print(f"Average: {average:.2f} px/m")

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
