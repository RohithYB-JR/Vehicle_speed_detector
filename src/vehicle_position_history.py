
import sys
import json
import csv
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
# 1. FILE PATHS AND SETTINGS
# --------------------------------------------------

VIDEO_PATH = RAW_VIDEO_DIR / PRIMARY_VIDEO
REGION_PATH = CALIBRATION_DIR / "road_regions.json"
CSV_PATH = PROCESSED_DIR / "vehicle_positions.csv"

PROCESS_EVERY_N_FRAMES = 2
MAX_PROCESSING_FRAMES = 500

INFERENCE_WIDTH = 1280
INFERENCE_HEIGHT = 720

CHECKPOINT_INTERVAL = 25

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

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
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise ValueError("Invalid video FPS.")

# Scale calibration points to original video dimensions
scale_x = width / reference_width
scale_y = height / reference_height

left_polygon = np.round(
    left_polygon * [scale_x, scale_y]
).astype(np.int32)

right_polygon = np.round(
    right_polygon * [scale_x, scale_y]
).astype(np.int32)

# Scale polygons to inference resolution
sx = INFERENCE_WIDTH / width
sy = INFERENCE_HEIGHT / height

scaled_left_polygon = np.round(
    left_polygon * [sx, sy]
).astype(np.int32)

scaled_right_polygon = np.round(
    right_polygon * [sx, sy]
).astype(np.int32)

# --------------------------------------------------
# 4. LOAD MODEL AND PREPARE DATA
# --------------------------------------------------

model = YOLO(MODEL_NAME)

position_records = []
frame_number = 0
processed_frames = 0
last_saved_count = 0

fieldnames = [
    "frame",
    "timestamp_seconds",
    "track_id",
    "class_id",
    "carriageway",
    "center_x",
    "bottom_y"
]

def save_position_records(records):
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Checkpoint saved: {len(records)} records")

# --------------------------------------------------
# 5. PROCESS VIDEO
# --------------------------------------------------

print("\nStarting vehicle position history extraction...")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        if frame_number > MAX_PROCESSING_FRAMES:
            break

        # Process every fifth frame
        if (frame_number - 1) % PROCESS_EVERY_N_FRAMES != 0:
            continue

        processed_frames += 1

        timestamp = (frame_number - 1) / fps

        # Resize frame
        frame = cv2.resize(
            frame,
            (INFERENCE_WIDTH, INFERENCE_HEIGHT)
        )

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

        display_frame = frame.copy()

        # Draw road regions using scaled polygons
        overlay = display_frame.copy()

        cv2.fillPoly(
            overlay, [scaled_left_polygon], (0, 255, 0)
        )

        cv2.fillPoly(
            overlay, [scaled_right_polygon], (255, 150, 0)
        )

        display_frame = cv2.addWeighted(
            overlay, 0.12, display_frame, 0.88, 0
        )

        cv2.polylines(
            display_frame, [scaled_left_polygon],
            True, (0, 255, 0), 2
        )

        cv2.polylines(
            display_frame, [scaled_right_polygon],
            True, (255, 150, 0), 2
        )

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
            classes = result.boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(
                boxes, track_ids, classes
            ):

                x1, y1, x2, y2 = map(int, box)

                center_x = int((x1 + x2) / 2)
                bottom_y = int(y2)

                point = (center_x, bottom_y)

                left_inside = cv2.pointPolygonTest(
                    scaled_left_polygon, point, False
                ) >= 0

                right_inside = cv2.pointPolygonTest(
                    scaled_right_polygon, point, False
                ) >= 0

                if left_inside:
                    side = "LEFT"
                    color = (0, 255, 0)

                elif right_inside:
                    side = "RIGHT"
                    color = (255, 150, 0)

                else:
                    continue

                position_records.append({
                    "frame": frame_number,
                    "timestamp_seconds": round(timestamp, 4),
                    "track_id": track_id,
                    "class_id": class_id,
                    "carriageway": side,
                    "center_x": center_x,
                    "bottom_y": bottom_y
                })

                cv2.circle(
                    display_frame, point, 5, (0, 0, 255), -1
                )

                cv2.putText(
                    display_frame,
                    f"ID:{track_id} {side}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

        cv2.putText(
            display_frame,
            f"Source frame: {frame_number}/{MAX_PROCESSING_FRAMES}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("Vehicle Position History", display_frame)

        # Save checkpoint after every 25 processed frames
        if processed_frames - last_saved_count >= CHECKPOINT_INTERVAL:
            save_position_records(position_records)
            last_saved_count = processed_frames

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Processing stopped by user.")
            break

        if processed_frames % 10 == 0:
            print(
                f"Processed {processed_frames} sampled frames "
                f"(source frame {frame_number})"
            )

finally:
    cap.release()
    cv2.destroyAllWindows()

    # Save whatever was collected, even if processing is interrupted
    save_position_records(position_records)

print("\nPosition history extraction completed.")
print("Source frames read:", frame_number)
print("Sampled frames processed:", processed_frames)
print("Total position records:", len(position_records))
print(
    "Unique track IDs:",
    len(set(record["track_id"] for record in position_records))
)
print("CSV saved to:", CSV_PATH)