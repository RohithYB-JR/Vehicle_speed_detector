
import cv2
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = PROJECT_DIR / "data" / "raw" / "IMG_1500.mov"

OUTPUT_DIR = PROJECT_DIR / "data" / "calibration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "IMG_1500_calibration.jpg"

# Extract a frame at 150 seconds
TIMESTAMP_SECONDS = 150

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Could not open IMG_1500.mov")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_number = int(TIMESTAMP_SECONDS * fps)

cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

success, frame = cap.read()

if not success:
    raise RuntimeError("Could not extract the requested frame")

height, width = frame.shape[:2]

cv2.imwrite(str(OUTPUT_PATH), frame)

cap.release()

print("Calibration frame extracted successfully.")
print(f"Resolution: {width} x {height}")
print(f"Timestamp: {TIMESTAMP_SECONDS} seconds")
print(f"Saved to: {OUTPUT_PATH}")
