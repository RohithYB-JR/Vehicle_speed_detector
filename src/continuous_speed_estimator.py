# FILE: src/continuous_speed_estimator.py

import cv2
import json
import time
import numpy as np
import pandas as pd

from collections import defaultdict, deque
from ultralytics import YOLO
from config import settings


W = getattr(settings, "INFERENCE_FRAME_WIDTH", 640)
H = getattr(settings, "INFERENCE_FRAME_HEIGHT", 360)
IMG = getattr(settings, "ONNX_IMAGE_SIZE", 320)
CONF = getattr(settings, "DETECTION_CONFIDENCE", 0.20)

VIDEO = settings.RAW_VIDEO_DIR / settings.PRIMARY_VIDEO
MODEL = settings.PROJECT_DIR / "yolo11n.onnx"
OUT = settings.PROCESSED_DIR

SPEED_OUT = OUT / "continuous_speed_final.csv"
DET_OUT = OUT / "tracking_detections_final.csv"
TRACK_OUT = OUT / "track_lifecycle_final.csv"
VIDEO_OUT = OUT / "continuous_speed_final.mp4"

SPEED_COLUMNS = [
    "timestamp_seconds", "frame", "track_id", "class_id",
    "carriageway", "road_x_m", "road_y_m",
    "raw_speed_kmh", "estimated_speed_kmh",
    "speed_samples", "speed_limit_kmh",
    "calibration_status", "calibration_confidence"
]

DETECTION_COLUMNS = [
    "timestamp_seconds", "frame", "track_id", "class_id",
    "confidence", "carriageway", "inside_roi",
    "x1", "y1", "x2", "y2",
    "bottom_center_x", "bottom_center_y"
]

TRACK_COLUMNS = [
    "track_id", "class_id", "first_seen_seconds",
    "last_seen_seconds", "frames_seen", "roi_frames",
    "max_detection_gap_seconds", "carriageway",
    "duration_seconds"
]


def load_calibration(side):
    path = OUT.parent / "calibration" / f"metric_calibration_{side.lower()}.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python -m src.metric_calibration"
        )

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    matrix = np.asarray(
        data["homography_image_to_meters"], dtype=np.float64
    )

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid metric homography for {side}")

    return matrix, data


def transform_point(x, y, matrix, source_width, source_height):
    point = np.array(
        [[[x * source_width / W, y * source_height / H]]],
        dtype=np.float32
    )

    transformed = cv2.perspectiveTransform(point, matrix)[0][0]

    return float(transformed[0]), float(transformed[1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    calibration_dir = settings.CALIBRATION_DIR

    with open(calibration_dir / "road_regions.json", encoding="utf-8") as f:
        regions = json.load(f)

    source_width = int(regions["image_width"])
    source_height = int(regions["image_height"])

    polygons = {}

    for side in ("LEFT", "RIGHT"):
        polygon = np.asarray(regions[side.lower()], dtype=np.float32)
        polygon[:, 0] *= W / source_width
        polygon[:, 1] *= H / source_height
        polygons[side] = polygon.astype(np.int32)

    calibrations = {
        side: load_calibration(side)
        for side in ("LEFT", "RIGHT")
    }

    calibration_status = {
        side: calibrations[side][1]["calibration_status"]
        for side in calibrations
    }

    calibration_confidence = {
        side: calibrations[side][1]["calibration_confidence"]
        for side in calibrations
    }

    def side_for(x, y):
        for side in ("LEFT", "RIGHT"):
            if cv2.pointPolygonTest(
                polygons[side], (float(x), float(y)), False
            ) >= 0:
                return side
        return None

    print("Loading ONNX model...")
    if not MODEL.exists():
        raise FileNotFoundError(f"Model not found: {MODEL}")

    model = YOLO(str(MODEL), task="detect")

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise RuntimeError("Invalid video FPS.")

    writer = cv2.VideoWriter(
        str(VIDEO_OUT),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (W, H)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    tracker = getattr(
        settings, "TRACKER_CONFIG_PATH", settings.TRACKER_NAME
    )

    min_dt = settings.MIN_TIME_INTERVAL
    max_speed = settings.MAX_SPEED_KMH
    max_gap = getattr(settings, "MAX_SPEED_GAP_SECONDS", 2.0)
    expiry = getattr(settings, "TRACK_STATE_EXPIRY_SECONDS", 10.0)
    smooth_n = settings.SPEED_SMOOTHING_WINDOW
    min_samples = getattr(settings, "MIN_SPEED_SAMPLES_FOR_DISPLAY", 2)
    speed_limit = settings.SPEED_LIMIT_KMH

    min_track_frames = getattr(settings, "MIN_TRACK_FRAMES_FOR_SPEED", 10)
    min_track_duration = getattr(settings, "MIN_TRACK_DURATION_SECONDS", 1.0)

    baselines = {}
    histories = defaultdict(lambda: deque(maxlen=smooth_n))
    lifecycle = {}

    speeds = []
    detections = []

    frame_no = 0
    started = time.time()

    print(f"Processing {total_frames} frames at {fps:.3f} FPS")
    print("Calibration:", calibration_status)
    print("Confidence:", calibration_confidence)

    try:
        while True:
            ok, original_frame = cap.read()

            if not ok:
                break

            timestamp = frame_no / fps
            frame = cv2.resize(original_frame, (W, H))

            result = model.track(
                frame,
                persist=True,
                tracker=str(tracker),
                imgsz=IMG,
                conf=CONF,
                classes=settings.VEHICLE_CLASSES,
                device="cpu",
                verbose=False
            )[0]

            canvas = frame.copy()

            for side in ("LEFT", "RIGHT"):
                cv2.polylines(
                    canvas, [polygons[side]], True, (0, 255, 255), 2
                )

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                ids = result.boxes.id.int().cpu().tolist()
                classes = result.boxes.cls.int().cpu().tolist()
                confidences = result.boxes.conf.cpu().tolist()

                for box, track_id, class_id, confidence in zip(
                    boxes, ids, classes, confidences
                ):
                    x1, y1, x2, y2 = map(float, box)

                    center_x = (x1 + x2) / 2.0
                    bottom_y = y2

                    side = side_for(center_x, bottom_y)

                    item = lifecycle.setdefault(track_id, {
                        "track_id": track_id,
                        "class_id": class_id,
                        "first_seen_seconds": timestamp,
                        "last_seen_seconds": timestamp,
                        "frames_seen": 0,
                        "roi_frames": 0,
                        "max_detection_gap_seconds": 0.0,
                        "previous_seen": timestamp,
                        "carriageway": side or ""
                    })

                    gap = timestamp - item["previous_seen"]

                    item["max_detection_gap_seconds"] = max(
                        item["max_detection_gap_seconds"], gap
                    )

                    item["previous_seen"] = timestamp
                    item["last_seen_seconds"] = timestamp
                    item["frames_seen"] += 1

                    if side:
                        item["roi_frames"] += 1
                        item["carriageway"] = side

                    detections.append({
                        "timestamp_seconds": timestamp,
                        "frame": frame_no,
                        "track_id": track_id,
                        "class_id": class_id,
                        "confidence": confidence,
                        "carriageway": side or "",
                        "inside_roi": bool(side),
                        "x1": x1, "y1": y1,
                        "x2": x2, "y2": y2,
                        "bottom_center_x": center_x,
                        "bottom_center_y": bottom_y
                    })

                    display_speed = None

                    if side:
                        matrix = calibrations[side][0]

                        road_x, road_y = transform_point(
                            center_x, bottom_y, matrix,
                            source_width, source_height
                        )

                        old = baselines.get(track_id)

                        if old and (
                            timestamp - old["timestamp"] > max_gap
                            or old["side"] != side
                        ):
                            baselines.pop(track_id, None)
                            histories.pop(track_id, None)
                            old = None

                        if old is None:
                            baselines[track_id] = {
                                "timestamp": timestamp,
                                "road_y": road_y,
                                "side": side
                            }

                        elif timestamp - old["timestamp"] >= min_dt:
                            dt = timestamp - old["timestamp"]
                            distance = abs(road_y - old["road_y"])
                            raw_speed = (distance / dt) * 3.6

                            if np.isfinite(raw_speed) and 0 <= raw_speed <= max_speed:
                                histories[track_id].append(float(raw_speed))

                                display_speed = float(
                                    np.median(histories[track_id])
                                )

                                speeds.append({
                                    "timestamp_seconds": timestamp,
                                    "frame": frame_no,
                                    "track_id": track_id,
                                    "class_id": class_id,
                                    "carriageway": side,
                                    "road_x_m": road_x,
                                    "road_y_m": road_y,
                                    "raw_speed_kmh": raw_speed,
                                    "estimated_speed_kmh": display_speed,
                                    "speed_samples": len(histories[track_id]),
                                    "speed_limit_kmh": speed_limit,
                                    "calibration_status": calibration_status[side],
                                    "calibration_confidence": calibration_confidence[side]
                                })

                            baselines[track_id] = {
                                "timestamp": timestamp,
                                "road_y": road_y,
                                "side": side
                            }

                        elif histories[track_id]:
                            display_speed = float(
                                np.median(histories[track_id])
                            )

                    if (
                        display_speed is not None
                        and len(histories[track_id]) >= min_samples
                    ):
                        over = display_speed > speed_limit
                        color = (0, 0, 255) if over else (0, 220, 0)
                        label = f"ID {track_id} | {display_speed:.1f} km/h"
                        if over:
                            label += " | OVER LIMIT"
                    else:
                        color = (255, 220, 0)
                        label = f"ID {track_id} | Measuring..."

                    cv2.rectangle(
                        canvas,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color, 2
                    )

                    cv2.circle(
                        canvas,
                        (int(center_x), int(bottom_y)),
                        4, (0, 0, 255), -1
                    )

                    cv2.putText(
                        canvas, label,
                        (int(x1), max(18, int(y1) - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, color, 1, cv2.LINE_AA
                    )

            expired = [
                track_id for track_id, value in baselines.items()
                if timestamp - value["timestamp"] > expiry
            ]

            for track_id in expired:
                baselines.pop(track_id, None)
                histories.pop(track_id, None)

            cv2.putText(
                canvas,
                "Experimental speed estimation - unverified calibration",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (0, 255, 255), 1, cv2.LINE_AA
            )

            writer.write(canvas)
            frame_no += 1

            if frame_no % 100 == 0:
                elapsed = time.time() - started
                print(
                    f"{frame_no}/{total_frames} frames | "
                    f"{frame_no / max(elapsed, 0.001):.2f} FPS | "
                    f"{len(detections)} detections | "
                    f"{len(speeds)} speed records"
                )

    finally:
        cap.release()
        writer.release()

    for item in lifecycle.values():
        item["duration_seconds"] = (
            item["last_seen_seconds"] - item["first_seen_seconds"]
        )
        item.pop("previous_seen", None)

    life_df = pd.DataFrame(list(lifecycle.values()), columns=TRACK_COLUMNS)

    if not life_df.empty:
        valid_tracks = set(
            life_df.loc[
                (life_df["frames_seen"] >= min_track_frames)
                & (life_df["duration_seconds"] >= min_track_duration)
                & (life_df["roi_frames"] > 0),
                "track_id"
            ].tolist()
        )
    else:
        valid_tracks = set()

    speed_df = pd.DataFrame(speeds, columns=SPEED_COLUMNS)

    if not speed_df.empty:
        speed_df = speed_df[
            speed_df["track_id"].isin(valid_tracks)
        ].copy()

    detection_df = pd.DataFrame(
        detections, columns=DETECTION_COLUMNS
    )

    speed_df.to_csv(SPEED_OUT, index=False)
    detection_df.to_csv(DET_OUT, index=False)
    life_df.to_csv(TRACK_OUT, index=False)

    elapsed = time.time() - started

    print("\nPIPELINE COMPLETE")
    print("Frames:", frame_no)
    print("Elapsed seconds:", round(elapsed, 1))
    print("Average FPS:", round(frame_no / max(elapsed, 1e-9), 2))
    print("Track IDs:", len(lifecycle))
    print("Valid tracks:", len(valid_tracks))
    print("Tracked detections:", len(detections))
    print("Valid speed observations:", len(speed_df))
    print("Video:", VIDEO_OUT)
    print("Speed CSV:", SPEED_OUT)
    print("Detection diagnostics:", DET_OUT)
    print("Track lifecycle:", TRACK_OUT)
    print("Calibration confidence: UNVERIFIED")


if __name__ == "__main__":
    main()