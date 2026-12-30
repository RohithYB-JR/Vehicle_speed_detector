
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "yolo11n.pt"
IMAGE_SIZE = 320

print("Loading YOLO11n model...")

model = YOLO(MODEL_PATH)

print("Exporting model to ONNX...")
print("Image size:", IMAGE_SIZE)

onnx_path = model.export(
    format="onnx",
    imgsz=IMAGE_SIZE,
    dynamic=False,
    simplify=False,
    opset=12
)

print("\nExport completed successfully.")
print("ONNX model:", onnx_path)

if Path(onnx_path).exists():
    print("ONNX file size:", round(
        Path(onnx_path).stat().st_size / (1024 * 1024), 2
    ), "MB")
else:
    print("ERROR: ONNX file was not found.")