
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
from pathlib import Path
import time

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

INPUT_VIDEO = RAW_DIR / "IMG_1500.mov"
OUTPUT_VIDEO = PROCESSED_DIR / "continuous_speed_video.mp4"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# DETECTION SETTINGS
# --------------------------------------------------

MODEL_NAME = "yolo11n.pt"

CONFIDENCE = 0.20
IMAGE_SIZE = 960

VEHICLE_CLASSES = [2, 3, 5, 7]

DEVICE = "cpu"
TRACKER = "bytetrack.yaml"

# --------------------------------------------------
# SPEED SETTINGS
# --------------------------------------------------

SPEED_LIMIT_KMH = 80

SMOOTHING_WINDOW = 5
MIN_TIME_INTERVAL = 0.08
MAX_SPEED_KMH = 180

# Experimental lane-width-derived scale.
# These values are NOT verified physical calibration.
LEFT_PIXELS_PER_METER = 283.96
RIGHT_PIXELS_PER_METER = 282.32

# --------------------------------------------------
# VIDEO SETTINGS
# --------------------------------------------------

OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720

# --------------------------------------------------
# ROAD REGION POLYGONS
# Original image resolution: 3840 x 2160
# --------------------------------------------------

LEFT_ROAD_POINTS = np.array([
    [903, 720],
    [1728, 720],
    [1614, 1272],
    [57, 1164]
], dtype=np.float32)

RIGHT_ROAD_POINTS = np.array([
    [1953, 702],
    [2667, 660],
    [3783, 1266],
    [2112, 1428]
], dtype=np.float32)

# --------------------------------------------------
# PERSPECTIVE CALIBRATION POINTS
# Original image resolution: 3840 x 2160
# --------------------------------------------------

LEFT_SOURCE = np.array([
    [903, 720],
    [1728, 720],
    [1614, 1272],
    [57, 1164]
], dtype=np.float32)

RIGHT_SOURCE = np.array([
    [1961, 716],
    [2716, 684],
    [3139, 912],
    [2022, 1036]
], dtype=np.float32)

DESTINATION = np.array([
    [0, 0],
    [999, 0],
    [999, 699],
    [0, 699]
], dtype=np.float32)

LEFT_HOMOGRAPHY = cv2.getPerspectiveTransform(
    LEFT_SOURCE,
    DESTINATION
)

RIGHT_HOMOGRAPHY = cv2.getPerspectiveTransform(
    RIGHT_SOURCE,
    DESTINATION
)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def point_inside_polygon(point, polygon):

    return cv2.pointPolygonTest(
        polygon,
        point,
        False
    ) >= 0

def map_road_coordinate(x, y, carriageway):

    # Inference coordinates are 1280 x 720.
    # Calibration coordinates are 3840 x 2160.
    original_point = np.array(
        [[[x * 3.0, y * 3.0]]],
        dtype=np.float32
    )

    if carriageway == "LEFT":
        matrix = LEFT_HOMOGRAPHY
        scale = LEFT_PIXELS_PER_METER

    else:
        matrix = RIGHT_HOMOGRAPHY
        scale = RIGHT_PIXELS_PER_METER

    mapped = cv2.perspectiveTransform(
        original_point,
        matrix
    )[0][0]

    road_x = float(mapped[0])
    road_y = float(mapped[1])

    return road_x, road_y, scale

def identify_carriageway(x, y):

    point = (float(x * 3), float(y * 3))

    if point_inside_polygon(point, LEFT_ROAD_POINTS):
        return "LEFT"

    if point_inside_polygon(point, RIGHT_ROAD_POINTS):
        return "RIGHT"

    return None

def calculate_speed(track_id, road_y, scale, timestamp, history):

    records = history[track_id]

    records.append({
        "road_y": road_y,
        "timestamp": timestamp
    })

    # Keep enough history for speed smoothing.
    if len(records) > SMOOTHING_WINDOW + 1:
        records.popleft()

    if len(records) < 2:
        return None

    previous = records[-2]
    current = records[-1]

    dt = current["timestamp"] - previous["timestamp"]

    if dt < MIN_TIME_INTERVAL - 1e-9 or dt <= 0:
        return None

    distance_pixels = abs(
        current["road_y"] - previous["road_y"]
    )

    distance_meters = distance_pixels / scale

    speed = (distance_meters / dt) * 3.6

    if speed > MAX_SPEED_KMH:
        return None

    return speed

# --------------------------------------------------
# MAIN VIDEO PROCESSING
# --------------------------------------------------

def main():

    print("\nCONTINUOUS VEHICLE SPEED DETECTION")
    print("=" * 55)

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(INPUT_VIDEO)

    print("Loading YOLO model...")

    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        raise RuntimeError("Invalid video FPS.")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    # Track-specific speed history.
    speed_history = defaultdict(deque)

    # Last valid smoothed speed for each vehicle.
    displayed_speeds = {}

    # Previous speed estimates for rolling median.
    speed_values = defaultdict(
        lambda: deque(maxlen=SMOOTHING_WINDOW)
    )

    frame_number = 0
    annotated_frames = 0
    total_vehicle_detections = 0

    start_time = time.time()

    print(f"Video FPS: {fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Detection confidence: {CONFIDENCE}")
    print(f"Inference size: {IMAGE_SIZE}")
    print("Starting full-video processing...\n")

    while True:

        ret, original_frame = cap.read()

        if not ret:
            break

        frame_number += 1

        timestamp = (frame_number - 1) / fps

        frame = cv2.resize(
            original_frame,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT)
        )

        # YOLO + ByteTrack run on the same frame sequence.
        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            classes=VEHICLE_CLASSES,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        # Draw carriageway boundaries.
        left_polygon = (
            LEFT_ROAD_POINTS / 3.0
        ).astype(np.int32)

        right_polygon = (
            RIGHT_ROAD_POINTS / 3.0
        ).astype(np.int32)

        cv2.polylines(
            frame,
            [left_polygon],
            True,
            (255, 180, 0),
            2
        )

        cv2.polylines(
            frame,
            [right_polygon],
            True,
            (255, 180, 0),
            2
        )

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()

            track_ids = (
                result.boxes.id.int().cpu().tolist()
            )

            classes = (
                result.boxes.cls.int().cpu().tolist()
            )

            confidences = (
                result.boxes.conf.cpu().tolist()
            )

            for box, track_id, class_id, confidence in zip(
                boxes,
                track_ids,
                classes,
                confidences
            ):

                x1, y1, x2, y2 = map(int, box)

                # Bottom-centre is the road-contact point.
                contact_x = int((x1 + x2) / 2)
                contact_y = int(y2)

                carriageway = identify_carriageway(
                    contact_x,
                    contact_y
                )

                total_vehicle_detections += 1

                # Determine vehicle type.
                class_names = {
                    2: "CAR",
                    3: "MOTORCYCLE",
                    5: "BUS",
                    7: "TRUCK"
                }

                vehicle_type = class_names.get(
                    class_id,
                    "VEHICLE"
                )

                speed = None

                if carriageway is not None:

                    road_x, road_y, scale = map_road_coordinate(
                        contact_x,
                        contact_y,
                        carriageway
                    )

                    speed = calculate_speed(
                        track_id,
                        road_y,
                        scale,
                        timestamp,
                        speed_history
                    )

                if speed is not None:

                    speed_values[track_id].append(speed)

                    displayed_speeds[track_id] = float(
                        np.median(speed_values[track_id])
                    )

                # Retain last valid speed between updates.
                shown_speed = displayed_speeds.get(track_id)

                # Bounding box and label.
                if shown_speed is None:

                    color = (0, 200, 255)
                    speed_text = "Estimating"

                elif shown_speed > SPEED_LIMIT_KMH:

                    color = (0, 0, 255)
                    speed_text = f"{shown_speed:.1f} km/h | OVERSPEED"

                else:

                    color = (0, 255, 0)
                    speed_text = f"{shown_speed:.1f} km/h"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = f"ID {track_id} | {vehicle_type}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 25, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    speed_text,
                    (x1, max(y1 - 7, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    frame,
                    (contact_x, contact_y),
                    4,
                    (255, 255, 255),
                    -1
                )

        # System information.
        cv2.rectangle(
            frame,
            (10, 10),
            (450, 65),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            "CONTINUOUS VEHICLE SPEED DETECTION",
            (20, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Speed limit: {SPEED_LIMIT_KMH} km/h",
            (20, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1
        )

        writer.write(frame)

        if result.boxes is not None and result.boxes.id is not None:
            annotated_frames += 1

        if frame_number % 100 == 0:

            elapsed = time.time() - start_time

            progress = (
                frame_number / total_frames * 100
                if total_frames else 0
            )

            print(
                f"Frames: {frame_number}/{total_frames} "
                f"({progress:.1f}%) | "
                f"Elapsed: {elapsed / 60:.1f} min"
            )

    cap.release()
    writer.release()

    elapsed = time.time() - start_time

    print("\nPROCESSING COMPLETED")
    print("-" * 50)

    print(f"Frames processed: {frame_number}")
    print(f"Frames containing tracked vehicles: {annotated_frames}")
    print(f"Vehicle detection records: {total_vehicle_detections}")
    print(f"Processing time: {elapsed / 60:.2f} minutes")
    print(f"Output: {OUTPUT_VIDEO}")

    print("\nNOTE: Physical speed calibration remains unverified.")

if __name__ == "__main__":
    main()