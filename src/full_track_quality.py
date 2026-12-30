
import pandas as pd
from config import settings

FILE = settings.PROCESSED_DIR / "full_video_track_summary.csv"

df = pd.read_csv(FILE)

print("\nTRACK QUALITY ANALYSIS")
print("=" * 45)

print(f"Total track IDs: {len(df)}")
print(f"Tracks with 1 observation: {(df['observations'] == 1).sum()}")
print(f"Tracks with 2-5 observations: {df['observations'].between(2, 5).sum()}")
print(f"Tracks with 6-10 observations: {df['observations'].between(6, 10).sum()}")
print(f"Tracks with more than 10 observations: {(df['observations'] > 10).sum()}")

print("\nOBSERVATION COUNT STATISTICS")
print(df["observations"].describe().round(2))

print("\nTRACK DURATION STATISTICS (seconds)")
print(df["duration_seconds"].describe().round(2))

print("\nSHORTEST TRACKS")
print(
    df.sort_values("duration_seconds")[
        ["track_id", "carriageway", "observations",
         "duration_seconds", "average_speed_kmh"]
    ].head(10).to_string(index=False)
)

print("\nLONGEST TRACKS")
print(
    df.sort_values("duration_seconds", ascending=False)[
        ["track_id", "carriageway", "observations",
         "duration_seconds", "average_speed_kmh"]
    ].head(10).to_string(index=False)
)

print("\nTRACKS WITH VERY LOW AVERAGE SPEED (< 1 km/h)")
print(
    df[df["average_speed_kmh"] < 1][
        ["track_id", "carriageway", "observations",
         "duration_seconds", "average_speed_kmh"]
    ].to_string(index=False)
)
