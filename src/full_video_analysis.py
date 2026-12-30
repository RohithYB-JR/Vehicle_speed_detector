
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import settings

INPUT_FILE = settings.PROCESSED_DIR / "continuous_speed_full.csv"
OUTPUT_DIR = settings.PROCESSED_DIR

df = pd.read_csv(INPUT_FILE)

required = ["track_id", "timestamp_seconds", "estimated_speed_kmh", "carriageway"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["estimated_speed_kmh"] = pd.to_numeric(
    df["estimated_speed_kmh"], errors="coerce"
)

valid = df.dropna(subset=["estimated_speed_kmh"]).copy()
valid = valid[valid["estimated_speed_kmh"] >= 0]

if valid.empty:
    raise ValueError("No valid speed observations found.")

# Overall statistics
summary = pd.DataFrame([{
    "total_speed_observations": len(valid),
    "unique_tracks": valid["track_id"].nunique(),
    "average_speed_kmh": valid["estimated_speed_kmh"].mean(),
    "median_speed_kmh": valid["estimated_speed_kmh"].median(),
    "minimum_speed_kmh": valid["estimated_speed_kmh"].min(),
    "maximum_speed_kmh": valid["estimated_speed_kmh"].max(),
    "standard_deviation": valid["estimated_speed_kmh"].std()
}])

summary.to_csv(OUTPUT_DIR / "full_video_summary.csv", index=False)

# Per-track statistics
track_summary = valid.groupby(
    ["track_id", "carriageway"]
).agg(
    observations=("estimated_speed_kmh", "count"),
    average_speed_kmh=("estimated_speed_kmh", "mean"),
    median_speed_kmh=("estimated_speed_kmh", "median"),
    maximum_speed_kmh=("estimated_speed_kmh", "max"),
    minimum_speed_kmh=("estimated_speed_kmh", "min"),
    start_time=("timestamp_seconds", "min"),
    end_time=("timestamp_seconds", "max")
).reset_index()

track_summary["duration_seconds"] = (
    track_summary["end_time"] - track_summary["start_time"]
)

track_summary.to_csv(
    OUTPUT_DIR / "full_video_track_summary.csv", index=False
)

# Carriageway comparison
carriageway_summary = valid.groupby("carriageway").agg(
    observations=("estimated_speed_kmh", "count"),
    unique_tracks=("track_id", "nunique"),
    average_speed_kmh=("estimated_speed_kmh", "mean"),
    median_speed_kmh=("estimated_speed_kmh", "median"),
    maximum_speed_kmh=("estimated_speed_kmh", "max")
).reset_index()

carriageway_summary.to_csv(
    OUTPUT_DIR / "full_video_carriageway_summary.csv", index=False
)

# Speed distribution
plt.figure(figsize=(10, 5))
plt.hist(valid["estimated_speed_kmh"], bins=25, edgecolor="black")
plt.xlabel("Estimated speed (km/h)")
plt.ylabel("Number of observations")
plt.title("Full Video - Speed Distribution")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "full_video_speed_distribution.png")
plt.close()

# Speed over time
plt.figure(figsize=(12, 5))
plt.scatter(
    valid["timestamp_seconds"],
    valid["estimated_speed_kmh"],
    s=8,
    alpha=0.6
)
plt.xlabel("Video time (seconds)")
plt.ylabel("Estimated speed (km/h)")
plt.title("Full Video - Speed Over Time")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "full_video_speed_over_time.png")
plt.close()

print("\nFULL VIDEO ANALYSIS COMPLETED")
print("=" * 40)
print(summary.to_string(index=False))
print("\nCARRIAGEWAY COMPARISON")
print(carriageway_summary.to_string(index=False))
print("\nTrack summary saved.")
print("All analysis files saved in:", OUTPUT_DIR)
