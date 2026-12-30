
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "vehicle_positions.csv"
)

OUTPUT_PATH = (
    PROJECT_DIR / "data" / "processed"
    / "track_quality_report.csv"
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(CSV_PATH)

if df.empty:
    raise ValueError("Position history CSV is empty.")

df = df.sort_values(
    ["track_id", "timestamp_seconds"]
)

# --------------------------------------------------
# 3. ANALYSE EACH TRACK
# --------------------------------------------------

track_reports = []

for track_id, group in df.groupby("track_id"):

    group = group.sort_values("timestamp_seconds")

    times = group["timestamp_seconds"].to_numpy()
    x = group["center_x"].to_numpy()
    y = group["bottom_y"].to_numpy()

    observations = len(group)

    duration = times[-1] - times[0]

    time_gaps = np.diff(times)

    max_gap = (
        np.max(time_gaps)
        if len(time_gaps) > 0
        else 0
    )

    displacement = np.sqrt(
        (x[-1] - x[0]) ** 2 +
        (y[-1] - y[0]) ** 2
    )

    # Preliminary quality classification
    if observations >= 4 and max_gap <= 0.4:
        quality = "GOOD"

    elif observations >= 3 and max_gap <= 0.6:
        quality = "MODERATE"

    else:
        quality = "INSUFFICIENT"

    track_reports.append({
        "track_id": track_id,
        "carriageway": group["carriageway"].iloc[0],
        "class_id": group["class_id"].iloc[0],
        "observations": observations,
        "start_time": round(times[0], 3),
        "end_time": round(times[-1], 3),
        "duration_seconds": round(duration, 3),
        "maximum_gap_seconds": round(max_gap, 3),
        "pixel_displacement": round(displacement, 2),
        "quality": quality
    })

# --------------------------------------------------
# 4. CREATE REPORT
# --------------------------------------------------

report = pd.DataFrame(track_reports)

report = report.sort_values(
    ["quality", "observations"],
    ascending=[True, False]
)

report.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 5. DISPLAY SUMMARY
# --------------------------------------------------

print("\nTRACK QUALITY ANALYSIS")
print("----------------------")

print("Total tracks:", len(report))

print("\nQuality distribution:")
print(report["quality"].value_counts())

print("\nDetailed track report:")
print(report.to_string(index=False))

print("\nReport saved to:")
print(OUTPUT_PATH)