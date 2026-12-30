
import cv2
import numpy as np
import pandas as pd
import torch
import ultralytics

print("VEHICLE SPEED DETECTION")
print("----------------------")

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("PyTorch:", torch.__version__)
print("Ultralytics:", ultralytics.__version__)

print("CUDA available:", torch.cuda.is_available())

print("----------------------")
print("Environment check completed!")