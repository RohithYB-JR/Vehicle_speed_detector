
# ==========================================
# VEHICLE SPEED ESTIMATION - CONFIGURATION
# ==========================================

from pathlib import Path

# ------------------------------------------
# 1. Project paths
# ------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_VIDEO_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CALIBRATION_DIR = PROJECT_DIR / "data" / "calibration"

PRIMARY_VIDEO = "IMG_1500.mov"

# ------------------------------------------
# 2. Camera configuration
# ------------------------------------------

CAMERA_WIDTH = 3840
CAMERA_HEIGHT = 2160
CAMERA_FPS = 25

CAMERA_TYPE = "fixed"
CAMERA_VIEW = "elevated_oblique"

# ------------------------------------------
# 3. Road measurements
# ------------------------------------------

# Provisional assumption - editable
LANE_WIDTH_METERS = 3.5

# Number of lanes on each carriageway
LANES_PER_CARRIAGEWAY = 3

# Longitudinal reference distance.
# Set this after identifying a known road distance.
REFERENCE_LENGTH_METERS = None

# ------------------------------------------
# 4. Vehicle detection settings
# ------------------------------------------

MODEL_NAME = "yolo11n.pt"

CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 640

VEHICLE_CLASSES = [2, 3, 5, 7]

# ------------------------------------------
# 5. Tracking configuration
# ------------------------------------------

TRACKER_NAME = "bytetrack.yaml"

TRACK_BUFFER = 30

# ------------------------------------------
# 6. Speed estimation settings
# ------------------------------------------

SPEED_UNIT = "km/h"

# Number of recent observations used for smoothing
SPEED_SMOOTHING_WINDOW = 5

# Minimum time between speed observations
MIN_TIME_INTERVAL = 0.5

# Maximum plausible speed for filtering
MAX_SPEED_KMH = 180

# ------------------------------------------
# 7. Traffic configuration
# ------------------------------------------

CARRIAGEWAYS = ["left", "right"]

# ------------------------------------------
# 8. Speed limit configuration
# ------------------------------------------

SPEED_LIMIT_KMH = 80

# ------------------------------------------
# 9. Processing configuration
# ------------------------------------------

PROCESS_EVERY_N_FRAMES = 1

DISPLAY_VIDEO = True
SAVE_PROCESSED_VIDEO = True

# ------------------------------------------
# 10. Calibration configuration
# ------------------------------------------

# These will be filled after manually
# selecting road reference points.

LEFT_ROAD_POINTS = []
RIGHT_ROAD_POINTS = []

CALIBRATION_ENABLED = False

# ------------------------------------------

# Physical distance calibration
PHYSICAL_CALIBRATION_ENABLED = True

ASSUMED_LANE_WIDTH_METERS = 3.5

LEFT_PIXELS_PER_METER = 283.96
RIGHT_PIXELS_PER_METER = 282.32

CALIBRATION_TYPE = "ASSUMED_LANE_WIDTH"
CALIBRATION_CONFIDENCE = "UNVERIFIED"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

print("Project configuration loaded.")
print("Assumed lane width:", LANE_WIDTH_METERS, "metres")

TRACKER_CONFIG_PATH = PROJECT_DIR / "bytetrack_custom.yaml"
TRACK_STATE_EXPIRY_SECONDS = 10.0
MAX_SPEED_GAP_SECONDS = 2.0
MIN_SPEED_SAMPLES_FOR_DISPLAY = 2
VIOLATION_CONSECUTIVE_OBSERVATIONS = 2
VIOLATION_MAX_OBSERVATION_GAP_SECONDS = 2.0
INFERENCE_FRAME_WIDTH = 640
INFERENCE_FRAME_HEIGHT = 360
ONNX_IMAGE_SIZE = 320
DETECTION_CONFIDENCE = 0.20

# ==========================================
# FINAL PIPELINE SETTINGS
# ==========================================

# Track-quality filtering
MIN_TRACK_FRAMES_FOR_SPEED = 10
MIN_TRACK_DURATION_SECONDS = 1.0

# Tracking state management
TRACK_STATE_EXPIRY_SECONDS = 10.0
MAX_SPEED_GAP_SECONDS = 2.0

# Speed calculation
MIN_SPEED_SAMPLES_FOR_DISPLAY = 2
SPEED_SMOOTHING_WINDOW = 5
MIN_TIME_INTERVAL = 0.5
MAX_SPEED_KMH = 180

# Violation detection
VIOLATION_CONSECUTIVE_OBSERVATIONS = 2
VIOLATION_MAX_OBSERVATION_GAP_SECONDS = 2.0

# CPU inference
INFERENCE_FRAME_WIDTH = 640
INFERENCE_FRAME_HEIGHT = 360
ONNX_IMAGE_SIZE = 320
DETECTION_CONFIDENCE = 0.20

# Tracker
TRACKER_CONFIG_PATH = PROJECT_DIR / "bytetrack_custom.yaml"

# Calibration
CALIBRATION_TYPE = "METRIC_HOMOGRAPHY"
CALIBRATION_CONFIDENCE = "UNVERIFIED"