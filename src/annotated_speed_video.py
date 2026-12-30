
import cv2
import pandas as pd
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RAW_DIR = PROJECT_DIR / "data" / "raw"

INPUT_VIDEO = RAW_DIR / "IMG_1500.mov"
INPUT_CSV = PROCESSED_DIR / "vehicle_speed_estimates.csv"

OUTPUT_VIDEO = PROCESSED_DIR / "annotated_speed_video.mp4"

SPEED_COLUMN = "longitudinal_estimated_speed_kmh"

SPEED_LIMIT_KMH = 80

# Position-history CSV uses 1-based source frame numbers.
FRAME_NUMBER_OFFSET = 1

# Render output at this resolution for manageable processing.
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 720


def load_speed_data():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    df = pd.read_csv(INPUT_CSV)

    required_columns = [
        "track_id",
        "timestamp_seconds",
        "center_x",
        "bottom_y",
        "carriageway",
        SPEED_COLUMN
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    df = df.dropna(
        subset=[
            "center_x",
            "bottom_y",
            SPEED_COLUMN
        ]
    ).copy()

    return df


def prepare_frame_data(df):

    frame_data = defaultdict(list)

    for _, row in df.iterrows():

        # Recover the original sampled frame number.
        frame_number = round(
            row["timestamp_seconds"] * 25
        ) + FRAME_NUMBER_OFFSET

        frame_data[frame_number].append({
            "track_id": int(row["track_id"]),
            "x": int(row["center_x"]),
            "y": int(row["bottom_y"]),
            "speed": float(row[SPEED_COLUMN]),
            "carriageway": str(row["carriageway"])
        })

    return frame_data


def draw_vehicle_information(frame, vehicles):

    for vehicle in vehicles:

        x = vehicle["x"]
        y = vehicle["y"]

        track_id = vehicle["track_id"]
        speed = vehicle["speed"]
        carriageway = vehicle["carriageway"]

        # Green for normal estimates; red for potential violations.
        if speed > SPEED_LIMIT_KMH:
            color = (0, 0, 255)
            status = "OVERSPEED"
        else:
            color = (0, 255, 0)
            status = "NORMAL"

        # Draw the vehicle road-contact point.
        cv2.circle(
            frame,
            (x, y),
            6,
            color,
            -1
        )

        label = f"ID {track_id} | {speed:.1f} km/h"

        cv2.putText(
            frame,
            label,
            (x + 8, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

        side_label = f"{carriageway} | {status}"

        cv2.putText(
            frame,
            side_label,
            (x + 8, y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA
        )

    return frame


def main():

    print("\nANNOTATED VEHICLE SPEED VIDEO")
    print("=" * 50)

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(INPUT_VIDEO)

    df = load_speed_data()

    frame_data = prepare_frame_data(df)

    cap = cv2.VideoCapture(str(INPUT_VIDEO))

    if not cap.isOpened():
        raise RuntimeError("Unable to open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("Invalid video FPS.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Unable to create output video.")

    frame_index = 0
    annotated_frames = 0

    print(f"Input video: {INPUT_VIDEO.name}")
    print(f"Video FPS: {fps}")
    print(f"Speed records: {len(df)}")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_index += 1

        frame = cv2.resize(
            frame,
            (OUTPUT_WIDTH, OUTPUT_HEIGHT)
        )

        # Match the sampled frame to its speed records.
        vehicles = frame_data.get(frame_index, [])

        if vehicles:

            frame = draw_vehicle_information(
                frame,
                vehicles
            )

            annotated_frames += 1

        # Display system information.
        cv2.rectangle(
            frame,
            (10, 10),
            (470, 85),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            "VEHICLE SPEED ESTIMATION SYSTEM",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            f"Speed Limit: {SPEED_LIMIT_KMH} km/h",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        writer.write(frame)

        if frame_index % 100 == 0:
            print(f"Processed frames: {frame_index}")

    cap.release()
    writer.release()

    print("\nVIDEO GENERATION COMPLETED")
    print(f"Total frames processed: {frame_index}")
    print(f"Frames with speed annotations: {annotated_frames}")
    print(f"Output saved: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
