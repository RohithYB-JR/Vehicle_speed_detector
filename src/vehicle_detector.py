
import cv2
from ultralytics import YOLO
from pathlib import Path

# -------------------------------
# 1. Configuration
# -------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "raw" / "traffic.mp4"
OUTPUT_PATH = PROJECT_DIR / "data" / "processed" / "detected_vehicles.mp4"

MODEL_NAME = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640

# COCO class IDs:
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# -------------------------------
# 2. Load YOLO model
# -------------------------------

print("Loading YOLO model...")
model = YOLO(MODEL_NAME)

# -------------------------------
# 3. Open video
# -------------------------------

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Unable to open video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 25

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Unable to create output video.")

# -------------------------------
# 4. Vehicle detection
# -------------------------------

frame_number = 0

print("Starting vehicle detection...")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    results = model.predict(
        frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        classes=VEHICLE_CLASSES,
        device="cpu",
        verbose=False
    )

    result = results[0]
    vehicle_count = 0

    if result.boxes is not None:
        for box in result.boxes:
            vehicle_count += 1

    # Draw detection boxes and labels
    annotated_frame = result.plot()

    # Display vehicle count
    cv2.putText(
        annotated_frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    writer.write(annotated_frame)

    cv2.imshow(
        "Vehicle Detection System",
        annotated_frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -------------------------------
# 5. Release resources
# -------------------------------

cap.release()
writer.release()
cv2.destroyAllWindows()

print("Detection completed!")
print(f"Processed video saved at: {OUTPUT_PATH}")