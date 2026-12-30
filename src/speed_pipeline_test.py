
import cv2
import time
from ultralytics import YOLO

VIDEO_PATH = "data/raw/IMG_1500.mov"
OUTPUT_PATH = "data/processed/speed_pipeline_test.mp4"

MODEL_NAME = "yolo11n.pt"
CONFIDENCE = 0.20
IMAGE_SIZE = 640
MAX_SECONDS = 30

model = YOLO(MODEL_NAME)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(fps * MAX_SECONDS)

width, height = 960, 540

writer = cv2.VideoWriter(
    OUTPUT_PATH,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

start_time = time.time()
processed = 0

print("Starting 30-second performance test...")

while processed < total_frames:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.resize(frame, (width, height))

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        classes=[2, 3, 5, 7],
        device="cpu",
        verbose=False
    )

    annotated = results[0].plot()
    writer.write(annotated)

    processed += 1

    if processed % 50 == 0:
        elapsed = time.time() - start_time
        speed = processed / elapsed
        print(
            f"Frames: {processed}/{total_frames} | "
            f"Processing speed: {speed:.2f} FPS"
        )

cap.release()
writer.release()

elapsed = time.time() - start_time

print("\nTest completed.")
print(f"Frames processed: {processed}")
print(f"Time taken: {elapsed:.2f} seconds")
print(f"Average processing speed: {processed / elapsed:.2f} FPS")
print(f"Output: {OUTPUT_PATH}")
