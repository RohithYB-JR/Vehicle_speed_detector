
import cv2
import json
import numpy as np
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_DIR / "data" / "calibration" / "IMG_1500_calibration.jpg"
OUTPUT_DIR = PROJECT_DIR / "data" / "calibration"
OUTPUT_IMAGE = OUTPUT_DIR / "bird_eye_right.jpg"
OUTPUT_JSON = OUTPUT_DIR / "perspective_calibration_right.json"
# Preview dimensions
OUTPUT_WIDTH = 1000
OUTPUT_HEIGHT = 700

selected_points = []
display_scale = 1.0


def mouse_callback(event, x, y, flags, param):
    global selected_points

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(selected_points) < 4:
            # Convert displayed coordinates to original image coordinates
            original_x = int(x / display_scale)
            original_y = int(y / display_scale)

            selected_points.append([original_x, original_y])
            print(f"Point {len(selected_points)} selected: "
                  f"({original_x}, {original_y})")


def main():
    global display_scale, selected_points

    if not IMAGE_PATH.exists():
        print(f"Calibration image not found: {IMAGE_PATH}")
        return

    image = cv2.imread(str(IMAGE_PATH))

    if image is None:
        print("Could not load calibration image.")
        return

    height, width = image.shape[:2]

    # Resize image for display while preserving aspect ratio
    display_scale = min(1200 / width, 800 / height)
    display_width = int(width * display_scale)
    display_height = int(height * display_scale)

    print("\nPERSPECTIVE CALIBRATION")
    print("Select four points on the ROAD SURFACE.")
    print("Recommended order:")
    print("1. Top-left")
    print("2. Top-right")
    print("3. Bottom-right")
    print("4. Bottom-left")
    print("\nPress R to reset points.")
    print("Press ENTER after selecting four points.")
    print("Press ESC to exit.\n")

    window = "Select Road Calibration Points"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, mouse_callback)

    while True:
        display = cv2.resize(
            image, (display_width, display_height)
        )

        # Draw selected points and connecting lines
        for i, point in enumerate(selected_points):
            px = int(point[0] * display_scale)
            py = int(point[1] * display_scale)

            cv2.circle(display, (px, py), 7, (0, 255, 0), -1)
            cv2.putText(
                display, str(i + 1), (px + 10, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        if len(selected_points) > 1:
            display_points = np.array([
                [int(p[0] * display_scale),
                 int(p[1] * display_scale)]
                for p in selected_points
            ], dtype=np.int32)

            cv2.polylines(
                display,
                [display_points],
                len(selected_points) == 4,
                (0, 255, 255),
                2
            )

        cv2.imshow(window, display)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r"):
            selected_points = []
            print("Points reset.")

        elif key == 13:
            if len(selected_points) == 4:
                break
            print("Please select exactly four points first.")

        elif key == 27:
            cv2.destroyAllWindows()
            print("Calibration cancelled.")
            return

    cv2.destroyAllWindows()

    source_points = np.float32([
    [1953, 702],    # Top-left
    [2667, 660],    # Top-right
    [3783, 1266],   # Bottom-right
    [2112, 1428]    # Bottom-left
    ])

    # Destination is a normalized rectangular road plane
    destination_points = np.float32([
        [0, 0],
        [OUTPUT_WIDTH - 1, 0],
        [OUTPUT_WIDTH - 1, OUTPUT_HEIGHT - 1],
        [0, OUTPUT_HEIGHT - 1]
    ])

    matrix = cv2.getPerspectiveTransform(
        source_points, destination_points
    )

    bird_eye = cv2.warpPerspective(
        image, matrix, (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    cv2.imwrite(str(OUTPUT_IMAGE), bird_eye)

    calibration_data = {
        "image_width": width,
        "image_height": height,
        "source_points": source_points.tolist(),
        "destination_points": destination_points.tolist(),
        "homography_matrix": matrix.tolist(),
        "reference_length_meters": None,
        "calibration_status": "IMAGE_SPACE_ONLY",
        "coordinate_unit": "normalized_pixels"
    }

    with open(OUTPUT_JSON, "w") as file:
        json.dump(calibration_data, file, indent=4)

    print("\nCalibration preview generated.")
    print(f"Saved image: {OUTPUT_IMAGE}")
    print(f"Saved settings: {OUTPUT_JSON}")
    print("Real-world scale has not been established yet.")

    cv2.imshow("Bird's-Eye Preview", bird_eye)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
