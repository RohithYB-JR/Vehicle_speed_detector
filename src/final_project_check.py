
from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
CALIBRATION = ROOT / "data" / "calibration"
DASHBOARD = ROOT / "dashboard" / "app.py"

FILES = {
    "Final speed CSV": DATA / "continuous_speed_final.csv",
    "Detection diagnostics": DATA / "tracking_detections_final.csv",
    "Track lifecycle": DATA / "track_lifecycle_final.csv",
    "Violation events": DATA / "violation_events_final.csv",
    "Vehicle summary": DATA / "vehicle_summary_all.csv",
    "Repeated vehicle summary": DATA / "vehicle_summary_repeated.csv",
    "Dashboard summary": DATA / "dashboard_summary.json",
    "Processed video": DATA / "continuous_speed_final.mp4",
    "Left calibration": CALIBRATION / "metric_calibration_left.json",
    "Right calibration": CALIBRATION / "metric_calibration_right.json",
    "Dashboard application": DASHBOARD,
}

errors = []
warnings = []

def check(condition, success_message, error_message):
    if condition:
        print(f"[PASS] {success_message}")
    else:
        print(f"[FAIL] {error_message}")
        errors.append(error_message)

print("=" * 65)
print("VEHICLE SPEED ESTIMATION SYSTEM — FINAL PROJECT CHECK")
print("=" * 65)

# 1. Required files
print("\n1. Required project files")
for name, path in FILES.items():
    check(path.exists(), f"{name} found", f"{name} missing: {path}")

# Stop if core data files are unavailable
core_paths = [
    FILES["Final speed CSV"],
    FILES["Detection diagnostics"],
    FILES["Track lifecycle"],
    FILES["Violation events"],
    FILES["Vehicle summary"],
    FILES["Dashboard summary"],
]
if not all(path.exists() for path in core_paths):
    print("\nCannot continue data checks because one or more core files are missing.")
    sys.exit(1)

# 2. Load data
print("\n2. Loading generated data")
try:
    speed = pd.read_csv(FILES["Final speed CSV"])
    detections = pd.read_csv(FILES["Detection diagnostics"])
    lifecycle = pd.read_csv(FILES["Track lifecycle"])
    violations = pd.read_csv(FILES["Violation events"])
    vehicles = pd.read_csv(FILES["Vehicle summary"])

    with open(FILES["Dashboard summary"], "r", encoding="utf-8") as f:
        summary = json.load(f)

    print("[PASS] All core data files loaded")
except Exception as exc:
    print(f"[FAIL] Could not load project data: {exc}")
    sys.exit(1)

# 3. Required columns
print("\n3. Data structure")
required_speed = {
    "timestamp_seconds", "frame", "track_id", "class_id",
    "carriageway", "estimated_speed_kmh",
    "calibration_status", "calibration_confidence"
}
required_vehicle = {
    "track_id", "average_speed_kmh", "maximum_speed_kmh",
    "observation_count", "carriageway"
}
required_detection = {"frame", "track_id", "class_id"}
required_lifecycle = {"track_id"}

check(
    required_speed.issubset(speed.columns),
    "Speed CSV contains required columns",
    f"Speed CSV missing columns: {sorted(required_speed - set(speed.columns))}"
)
check(
    required_vehicle.issubset(vehicles.columns),
    "Vehicle summary contains required columns",
    f"Vehicle summary missing columns: {sorted(required_vehicle - set(vehicles.columns))}"
)
check(
    required_detection.issubset(detections.columns),
    "Detection diagnostics contains required columns",
    f"Detection diagnostics missing columns: {sorted(required_detection - set(detections.columns))}"
)
check(
    required_lifecycle.issubset(lifecycle.columns),
    "Track lifecycle contains required columns",
    f"Track lifecycle missing columns: {sorted(required_lifecycle - set(lifecycle.columns))}"
)

if not required_speed.issubset(speed.columns):
    print("\nCannot complete speed checks because required columns are missing.")
    sys.exit(1)

# 4. Data quality
print("\n4. Data quality")
speed_values = pd.to_numeric(speed["estimated_speed_kmh"], errors="coerce")
check(len(speed) > 0, f"Speed observations found: {len(speed):,}", "No speed observations found")
check(speed_values.notna().all(), "No missing or non-numeric speed values", "Speed column contains missing/non-numeric values")
check((speed_values >= 0).all(), "No negative speed estimates", "Negative speed estimates found")
check((speed_values <= 180).all(), "All estimates are within the configured 180 km/h sanity limit", "One or more estimates exceed 180 km/h")

if "track_id" in speed.columns:
    check(speed["track_id"].notna().all(), "All speed observations have track IDs", "Some speed observations have missing track IDs")

if {"track_id", "timestamp_seconds"}.issubset(speed.columns):
    duplicate_count = speed.duplicated(["track_id", "timestamp_seconds"]).sum()
    check(duplicate_count == 0, "No duplicate vehicle/timestamp records", f"Found {duplicate_count} duplicate vehicle/timestamp records")

# 5. Output consistency
print("\n5. Output consistency")
check(
    vehicles["track_id"].nunique() == len(vehicles),
    "Vehicle summary contains one row per vehicle",
    "Vehicle summary contains repeated track IDs"
)
check(
    lifecycle["track_id"].nunique() == len(lifecycle),
    "Track lifecycle contains one row per track ID",
    "Track lifecycle contains repeated track IDs"
)
check(
    set(speed["track_id"].dropna()).issubset(set(vehicles["track_id"].dropna())),
    "Every speed-observation track appears in the vehicle summary",
    "Some speed-observation track IDs are missing from the vehicle summary"
)

# 6. Calibration status
print("\n6. Calibration status")
for label, path in [
    ("Left", FILES["Left calibration"]),
    ("Right", FILES["Right calibration"])
]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                calibration = json.load(f)
            status = str(calibration.get("calibration_status", "NOT SPECIFIED"))
            print(f"[INFO] {label} calibration status: {status}")
            if status not in {"ASSUMED_REFERENCE", "UNVERIFIED", "IMAGE_SPACE_ONLY"}:
                warnings.append(f"Review {label.lower()} calibration status: {status}")
        except Exception as exc:
            warnings.append(f"Could not read {label.lower()} calibration: {exc}")

if "calibration_confidence" in speed.columns:
    confidence_values = speed["calibration_confidence"].dropna().astype(str).unique().tolist()
    print(f"[INFO] Speed CSV calibration confidence: {confidence_values}")
    if any(value.upper() != "UNVERIFIED" for value in confidence_values):
        warnings.append("Review calibration confidence labels in the speed CSV.")

# 7. Results summary
print("\n7. Project results")
print(f"Speed observations:       {len(speed):,}")
print(f"Unique vehicles:          {vehicles['track_id'].nunique():,}")
print(f"Detection records:        {len(detections):,}")
print(f"Tracked lifecycle records:{len(lifecycle):,}")
print(f"Violation events:         {len(violations):,}")

print(f"Mean estimated speed:     {speed_values.mean():.2f} km/h")
print(f"Median estimated speed:   {speed_values.median():.2f} km/h")
print(f"Maximum estimated speed:  {speed_values.max():.2f} km/h")

if "observation_count" in vehicles.columns:
    repeated = int((vehicles["observation_count"] >= 2).sum())
    single = int((vehicles["observation_count"] == 1).sum())
    print(f"Vehicles with repeated observations: {repeated:,}")
    print(f"Vehicles with one observation:       {single:,}")

if len(violations) == 0:
    warnings.append(
        "No qualifying overspeed events were detected. "
        "This does not prove that no vehicle exceeded the speed limit."
    )

warnings.append(
    "Physical calibration and speed accuracy have not been independently "
    "verified against measured road distances and ground-truth vehicle speeds."
)

# 8. Final status
print("\n8. Final check result")
for warning in warnings:
    print(f"[WARNING] {warning}")

if errors:
    print(f"\nRESULT: FAILED — {len(errors)} issue(s) need attention.")
    sys.exit(1)

print("\nRESULT: PASSED — required files and core data checks are complete.")
print("NOTE: A passed software check does not establish speed-measurement accuracy.")