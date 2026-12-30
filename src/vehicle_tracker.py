
import cv2
from ultralytics import YOLO
from pathlib import Path

# --------------------------------
# 1. Configuration
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "raw" / "traffic.mp4"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "tracked_vehicles.mp4"

MODEL_NAME = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640

VEHICLE_CLASSES = [2, 3, 5, 7]

# --------------------------------
# 2. Load model
# --------------------------------

print("Loading YOLO model...")
model = YOLO(MODEL_NAME)

# --------------------------------
# 3. Open video
# --------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video.")

# --------------------------------
# 4. Vehicle tracking
# --------------------------------

unique_vehicle_ids = set()
frame_number = 0

print("Starting vehicle tracking...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        classes=VEHICLE_CLASSES,
        device="cpu",
        verbose=False
    )

    result = results[0]

    current_ids = []

    if result.boxes is not None and result.boxes.id is not None:

        track_ids = result.boxes.id.int().cpu().tolist()

        current_ids = track_ids

        for track_id in track_ids:
            unique_vehicle_ids.add(track_id)

    # Draw bounding boxes and tracking IDs
    annotated_frame = result.plot()

    # Display tracking information
    cv2.putText(
        annotated_frame,
        f"Vehicles in frame: {len(current_ids)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Unique IDs observed: {len(unique_vehicle_ids)}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    writer.write(annotated_frame)

    cv2.imshow("Vehicle Tracking System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# --------------------------------
# 5. Release resources
# --------------------------------

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\nTracking completed!")
print("Total frames processed:", frame_number)
print("Unique tracking IDs observed:", len(unique_vehicle_ids))
print("Output saved at:", OUTPUT_PATH)