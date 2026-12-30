
import sys
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# Add project root to Python path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config.settings import (
    RAW_VIDEO_DIR,
    PROCESSED_DIR,
    CALIBRATION_DIR,
    PRIMARY_VIDEO,
    MODEL_NAME,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    VEHICLE_CLASSES,
    TRACKER_NAME,
)

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

VIDEO_PATH = RAW_VIDEO_DIR / PRIMARY_VIDEO
REGION_PATH = CALIBRATION_DIR / "road_regions.json"
OUTPUT_PATH = PROCESSED_DIR / "tracked_vehicles_roi.mp4"

if not VIDEO_PATH.exists():
    raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

if not REGION_PATH.exists():
    raise FileNotFoundError(f"Road regions not found: {REGION_PATH}")

# --------------------------------------------------
# 2. LOAD ROAD REGIONS
# --------------------------------------------------

with open(REGION_PATH, "r") as file:
    region_data = json.load(file)

reference_width = region_data["image_width"]
reference_height = region_data["image_height"]

left_polygon = np.array(region_data["left"], dtype=np.float32)
right_polygon = np.array(region_data["right"], dtype=np.float32)

# --------------------------------------------------
# 3. OPEN VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise ValueError("Invalid video FPS.")

# Scale calibration coordinates if video dimensions differ
scale_x = width / reference_width
scale_y = height / reference_height

left_polygon = np.round(
    left_polygon * [scale_x, scale_y]
).astype(np.int32)

right_polygon = np.round(
    right_polygon * [scale_x, scale_y]
).astype(np.int32)

# --------------------------------------------------
# 4. VIDEO OUTPUT
# --------------------------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

# --------------------------------------------------
# 5. LOAD YOLO MODEL
# --------------------------------------------------

model = YOLO(MODEL_NAME)

# Track unique IDs observed inside the road regions
observed_ids = set()

frame_number = 0

print("\nStarting YOLO + ByteTrack + Road ROI processing")
print("Input:", VIDEO_PATH)
print("Output:", OUTPUT_PATH)

# --------------------------------------------------
# 6. PROCESS VIDEO
# --------------------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # Detect and track vehicles
    results = model.track(
        frame,
        persist=True,
        tracker=TRACKER_NAME,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        classes=VEHICLE_CLASSES,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Draw road region boundaries
    display_frame = frame.copy()

    overlay = display_frame.copy()

    cv2.fillPoly(overlay, [left_polygon], (0, 255, 0))
    cv2.fillPoly(overlay, [right_polygon], (255, 150, 0))

    display_frame = cv2.addWeighted(
        overlay, 0.15, display_frame, 0.85, 0
    )

    cv2.polylines(
        display_frame, [left_polygon], True, (0, 255, 0), 3
    )

    cv2.polylines(
        display_frame, [right_polygon], True, (255, 150, 0), 3
    )

    left_count = 0
    right_count = 0

    if result.boxes is not None and result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.int().cpu().tolist()
        classes = result.boxes.cls.int().cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()

        for box, track_id, class_id, confidence in zip(
            boxes, track_ids, classes, confidences
        ):

            x1, y1, x2, y2 = map(int, box)

            # Bottom-centre: approximate road contact point
            bottom_center = (
                int((x1 + x2) / 2),
                int(y2)
            )

            # Check whether vehicle belongs to a carriageway
            left_inside = cv2.pointPolygonTest(
                left_polygon,
                bottom_center,
                False
            ) >= 0

            right_inside = cv2.pointPolygonTest(
                right_polygon,
                bottom_center,
                False
            ) >= 0

            if left_inside:
                side = "LEFT"
                color = (0, 255, 0)
                left_count += 1

            elif right_inside:
                side = "RIGHT"
                color = (255, 150, 0)
                right_count += 1

            else:
                continue

            observed_ids.add(track_id)

            class_name = model.names[class_id]

            label = (
                f"ID:{track_id} {class_name} "
                f"{side} {confidence:.2f}"
            )

            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.circle(
                display_frame,
                bottom_center,
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # Display counts
    cv2.putText(
        display_frame,
        f"Left vehicles: {left_count}",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Right vehicles: {right_count}",
        (30, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 150, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Frame: {frame_number}/{total_frames}",
        (30, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    writer.write(display_frame)

    cv2.imshow("Vehicle Tracking with Road ROI", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Processing stopped by user.")
        break

    if frame_number % 100 == 0:
        print(f"Processed {frame_number}/{total_frames} frames")

# --------------------------------------------------
# 7. CLEANUP
# --------------------------------------------------

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\nProcessing completed.")
print("Total frames processed:", frame_number)
print("Unique track IDs observed in ROI:", len(observed_ids))
print("Output saved to:", OUTPUT_PATH)
