
import cv2
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

SUPPORTED_FORMATS = {".mp4", ".mov", ".avi", ".mkv"}

video_files = [
    path for path in RAW_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
]

print("\nVIDEO DATASET INVENTORY")
print("=" * 60)

if not video_files:
    print("No supported video files found.")
for index, video_path in enumerate(video_files, start=1):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"\n{index}. {video_path.name}")
        print("   Status: Cannot open video")
        cap.release()
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = frames / fps if fps > 0 else 0

    print(f"\n{index}. {video_path.name}")
    print(f"   Folder: {video_path.parent}")
    print(f"   Format: {video_path.suffix}")
    print(f"   Resolution: {width} x {height}")
    print(f"   FPS: {fps:.2f}")
    print(f"   Frames: {frames}")
    print(f"   Duration: {duration:.2f} seconds")
    print("   Status: Readable")

    cap.release()

print("\n" + "=" * 60)
print("Inventory completed.")
