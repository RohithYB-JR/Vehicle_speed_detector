
import cv2
from pathlib import Path
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_FORMATS = {".mp4", ".mov", ".avi", ".mkv"}

video_files = sorted([
    p for p in RAW_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in SUPPORTED_FORMATS
])

columns = 3
thumbnail_width = 480
thumbnail_height = 270
header_height = 35

thumbnails = []

for video_path in video_files:

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Sample frames at 25%, 50%, and 75%
    for fraction in [0.25, 0.50, 0.75]:

        frame_number = int(frame_count * fraction)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        ret, frame = cap.read()

        if not ret:
            continue

        frame = cv2.resize(
            frame,
            (thumbnail_width, thumbnail_height)
        )

        time_seconds = frame_number / fps if fps > 0 else 0

        header = np.zeros(
            (header_height, thumbnail_width, 3),
            dtype=np.uint8
        )

        label = (
            f"{video_path.name} | "
            f"{time_seconds:.1f}s"
        )

        cv2.putText(
            header,
            label,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        thumbnail = np.vstack([header, frame])
        thumbnails.append(thumbnail)

    cap.release()

if not thumbnails:
    raise RuntimeError("No preview frames could be generated.")

rows = (len(thumbnails) + columns - 1) // columns

sheet = np.zeros(
    (
        rows * (thumbnail_height + header_height),
        columns * thumbnail_width,
        3
    ),
    dtype=np.uint8
)

for index, thumbnail in enumerate(thumbnails):

    row = index // columns
    column = index % columns

    y = row * (thumbnail_height + header_height)
    x = column * thumbnail_width

    sheet[
        y:y + thumbnail.shape[0],
        x:x + thumbnail.shape[1]
    ] = thumbnail

output_path = OUTPUT_DIR / "video_contact_sheet.jpg"

cv2.imwrite(str(output_path), sheet)

print("Preview generated successfully!")
print("Location:", output_path)
print("Total preview frames:", len(thumbnails))
