import torch
from ultralytics import YOLO
from config import settings
data=settings.PROJECT_DIR/"motorcycle_dataset"/"data.yaml"
if not data.exists():
    raise FileNotFoundError(f"Create labelled YOLO dataset first: {data}")
device=0 if torch.cuda.is_available() else "cpu"
if device=="cpu":
    print("WARNING: CPU training will be very slow; prefer a cloud CUDA GPU.")
model=YOLO("yolo11n.pt")
model.train(data=str(data),epochs=50,imgsz=640,batch=8 if device==0 else 2,
            device=device,workers=2,project=str(settings.PROJECT_DIR/"runs"),
            name="vehicle_motorcycle_finetune",patience=10)
